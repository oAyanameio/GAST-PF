"""Point the forecaster at GAAD while keeping old checkpoints loadable."""
PATH = "src/model/trajectory_forecaster.py"
src = open(PATH, encoding="utf-8").read()

old = "from .layers.goal_guided_decoder import GoalGuidedDecoder"
new = "from .layers.gap_aware_anchor_decoder import GapAwareAnchorDecoder"
assert old in src, "import not found"
src = src.replace(old, new, 1)

old = "        self.goal_guided_decoder = GoalGuidedDecoder("
new = "        # 缺失感知锚点解码器（GAAD）。属性名保持 goal_guided_decoder，\n        # 以便旧 checkpoint 的键无需重映射即可加载。\n        self.goal_guided_decoder = GapAwareAnchorDecoder("
assert old in src, "constructor not found"
src = src.replace(old, new, 1)

open(PATH, "w", encoding="utf-8").write(src)
print("patched", PATH)
