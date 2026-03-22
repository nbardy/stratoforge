from stratoforge.grammar.models import ExpiryTopology, StrikeTopology


SAME_EXPIRY = ExpiryTopology(mode="same_expiry", term_patterns=((1.0,),))
FRONT_BACK = ExpiryTopology(
    mode="front_back",
    term_patterns=((0.5, 1.0), (1.0, 2.0), (1.0, 3.0)),
)

SINGLE_AROUND = StrikeTopology(mode="single", width_patterns=((0,),), direction="around")
SINGLE_UP = StrikeTopology(mode="single", width_patterns=((0,),), direction="up")
SINGLE_DOWN = StrikeTopology(mode="single", width_patterns=((0,),), direction="down")

VERTICAL_UP = StrikeTopology(
    mode="vertical",
    width_patterns=((1,), (2,), (3,), (4,), (5,)),
    direction="up",
)
VERTICAL_DOWN = StrikeTopology(
    mode="vertical",
    width_patterns=((1,), (2,), (3,), (4,), (5,)),
    direction="down",
)

STRANGLE_AROUND = StrikeTopology(
    mode="strangle",
    width_patterns=((1, 1), (1, 2), (2, 2), (2, 3)),
    direction="around",
)
FLY_SYMMETRIC_UP = StrikeTopology(
    mode="fly_symmetric",
    width_patterns=((1,), (2,), (3,)),
    direction="up",
)
FLY_SYMMETRIC_DOWN = StrikeTopology(
    mode="fly_symmetric",
    width_patterns=((1,), (2,), (3,)),
    direction="down",
)
FLY_BROKEN_UP = StrikeTopology(
    mode="fly_broken",
    width_patterns=((1, 2), (1, 3), (2, 3), (2, 4)),
    direction="up",
)
FLY_BROKEN_DOWN = StrikeTopology(
    mode="fly_broken",
    width_patterns=((1, 2), (1, 3), (2, 3), (2, 4)),
    direction="down",
)
CONDOR_AROUND = StrikeTopology(
    mode="condor",
    width_patterns=((1, 1), (1, 2), (2, 2), (0, 1), (0, 2)),
    direction="around",
)
CALENDAR_SAME = StrikeTopology(mode="calendar_same", width_patterns=((0,),), direction="around")
DIAGONAL_UP = StrikeTopology(
    mode="diagonal_shift",
    width_patterns=((-2,), (-1,), (0,), (1,), (2,)),
    direction="up",
)
DIAGONAL_DOWN = StrikeTopology(
    mode="diagonal_shift",
    width_patterns=((-2,), (-1,), (0,), (1,), (2,)),
    direction="down",
)
