from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .bates import BatesParams
from .heston import HestonParams
from .merton_jump import MJDParams
from .variance_gamma import VGParams


CacheParamType = HestonParams | VGParams | MJDParams | BatesParams


@dataclass(frozen=True)
class CalibrationCacheKey:
    """Stable key for a calibration result."""

    model: str
    scope_id: str
    spot: float
    risk_free_rate: float
    dividend_yield: float
    quote_slice_hash: str

    def cache_id(self) -> str:
        return (
            f"{self.model}|scope={self.scope_id}|spot={_format_float(self.spot)}|"
            f"r={_format_float(self.risk_free_rate)}|"
            f"q={_format_float(self.dividend_yield)}|"
            f"quotes={self.quote_slice_hash}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "scope_id": self.scope_id,
            "spot": self.spot,
            "risk_free_rate": self.risk_free_rate,
            "dividend_yield": self.dividend_yield,
            "quote_slice_hash": self.quote_slice_hash,
        }


@dataclass(frozen=True)
class CalibrationCacheEntry:
    """JSON-friendly representation of a calibrated model fit."""

    key: CalibrationCacheKey
    params: CacheParamType
    diagnostics: dict[str, Any]
    quote_slice: tuple[dict[str, Any], ...]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.to_dict(),
            "params": serialize_params(self.params),
            "diagnostics": _to_jsonable(self.diagnostics),
            "quote_slice": [dict(item) for item in self.quote_slice],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CalibrationCacheEntry:
        key_payload = payload["key"]
        key = CalibrationCacheKey(
            model=str(key_payload["model"]),
            scope_id=str(key_payload.get("scope_id", "")),
            spot=float(key_payload["spot"]),
            risk_free_rate=float(key_payload["risk_free_rate"]),
            dividend_yield=float(key_payload["dividend_yield"]),
            quote_slice_hash=str(key_payload["quote_slice_hash"]),
        )
        params = deserialize_params(payload["params"])
        diagnostics = dict(payload.get("diagnostics", {}))
        quote_slice = tuple(
            dict(item) for item in payload.get("quote_slice", [])
        )
        created_at = str(payload.get("created_at", ""))
        return cls(
            key=key,
            params=params,
            diagnostics=diagnostics,
            quote_slice=quote_slice,
            created_at=created_at,
        )


def _format_float(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"Calibration cache does not support non-finite float values: {value!r}")
    return format(float(value), ".15g")


def _quote_value(quote: Any, *names: str, default: Any = None) -> Any:
    if isinstance(quote, Mapping):
        for name in names:
            if name in quote:
                return quote[name]
        return default
    for name in names:
        if hasattr(quote, name):
            return getattr(quote, name)
    return default


def _normalize_quote_slice(quotes: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    normalized: list[dict[str, Any]] = []
    for quote in quotes:
        time_to_expiry = _quote_value(quote, "T", "time_to_expiry", "timeToExpiry")
        market_price = _quote_value(quote, "market_price", "marketPrice", "mid")
        normalized.append(
            {
                "strike": float(_quote_value(quote, "strike")),
                "time_to_expiry": float(time_to_expiry),
                "market_price": float(market_price),
                "right": str(_quote_value(quote, "right")).upper(),
                "weight": float(_quote_value(quote, "weight", default=1.0)),
            }
        )
    normalized.sort(
        key=lambda item: (
            item["right"],
            item["time_to_expiry"],
            item["strike"],
            item["market_price"],
            item["weight"],
        )
    )
    return tuple(normalized)


def quote_slice_hash(quotes: Sequence[Any]) -> str:
    normalized = _normalize_quote_slice(quotes)
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_calibration_key(
    *,
    model: str,
    scope_id: str = "",
    spot: float,
    risk_free_rate: float,
    dividend_yield: float,
    quotes: Sequence[Any],
) -> CalibrationCacheKey:
    return CalibrationCacheKey(
        model=model,
        scope_id=scope_id,
        spot=float(spot),
        risk_free_rate=float(risk_free_rate),
        dividend_yield=float(dividend_yield),
        quote_slice_hash=quote_slice_hash(quotes),
    )


def serialize_params(params: CacheParamType) -> dict[str, Any]:
    if isinstance(params, HestonParams):
        return {"type": "HestonParams", "values": asdict(params)}
    if isinstance(params, VGParams):
        return {"type": "VGParams", "values": asdict(params)}
    if isinstance(params, MJDParams):
        return {"type": "MJDParams", "values": asdict(params)}
    if isinstance(params, BatesParams):
        return {"type": "BatesParams", "values": asdict(params)}
    raise TypeError(f"Unsupported calibration params type: {type(params)!r}")


def deserialize_params(payload: Mapping[str, Any]) -> CacheParamType:
    param_type = str(payload["type"])
    values = dict(payload["values"])
    if param_type == "HestonParams":
        return HestonParams(**values)
    if param_type == "VGParams":
        return VGParams(**values)
    if param_type == "MJDParams":
        return MJDParams(**values)
    if param_type == "BatesParams":
        return BatesParams(**values)
    raise ValueError(f"Unsupported cached parameter type: {param_type!r}")


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return {key: _to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_to_jsonable(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


class CalibrationCache:
    """Small JSON-backed cache for calibration outputs."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._entries: dict[str, CalibrationCacheEntry] = {}

    @classmethod
    def load(cls, path: str | Path) -> CalibrationCache:
        cache = cls(path)
        cache.reload()
        return cache

    def reload(self) -> None:
        self._entries.clear()
        if self.path is None or not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if int(payload.get("version", 1)) != 1:
            raise ValueError("Unsupported calibration cache version")
        for key_id, entry_payload in payload.get("entries", {}).items():
            entry = CalibrationCacheEntry.from_dict(entry_payload)
            self._entries[key_id] = entry

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("A path is required to save the calibration cache")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "entries": {
                key_id: entry.to_dict()
                for key_id, entry in sorted(self._entries.items(), key=lambda item: item[0])
            },
        }
        target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        self.path = target

    def make_key(
        self,
        *,
        model: str,
        scope_id: str = "",
        spot: float,
        risk_free_rate: float,
        dividend_yield: float,
        quotes: Sequence[Any],
    ) -> CalibrationCacheKey:
        return build_calibration_key(
            model=model,
            scope_id=scope_id,
            spot=spot,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            quotes=quotes,
        )

    def has(self, key: CalibrationCacheKey) -> bool:
        return key.cache_id() in self._entries

    def get(self, key: CalibrationCacheKey) -> CalibrationCacheEntry | None:
        return self._entries.get(key.cache_id())

    def latest_for_model(self, model: str, *, scope_id: str | None = None) -> CalibrationCacheEntry | None:
        candidates = [
            entry
            for entry in self._entries.values()
            if entry.key.model == model and (scope_id is None or entry.key.scope_id == scope_id)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda entry: entry.created_at)

    def put(
        self,
        *,
        key: CalibrationCacheKey,
        params: CacheParamType,
        diagnostics: Mapping[str, Any] | None = None,
        quotes: Sequence[Any] | None = None,
    ) -> CalibrationCacheEntry:
        quote_slice = _normalize_quote_slice(quotes or [])
        entry = CalibrationCacheEntry(
            key=key,
            params=params,
            diagnostics=dict(diagnostics or {}),
            quote_slice=quote_slice,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._entries[key.cache_id()] = entry
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "entries": {
                key_id: entry.to_dict()
                for key_id, entry in sorted(self._entries.items(), key=lambda item: item[0])
            },
        }
