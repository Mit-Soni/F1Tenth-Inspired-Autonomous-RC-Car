from .classical import PurePursuitController, StanleyController, FollowTheGapController, HybridController, WallFollowController, MPCLiteController
from .magnetic import MagneticControllerAdapter, MagneticAssistController

CONTROLLERS = {
    "pure_pursuit": PurePursuitController,
    "stanley": StanleyController,
    "follow_gap": FollowTheGapController,
    "hybrid": HybridController,
    "wall_follow": WallFollowController,
    "mpc_lite": MPCLiteController,
    "magnetic": MagneticControllerAdapter,
    "magnetic_assist": MagneticAssistController,
}
