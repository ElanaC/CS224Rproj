__all__ = ["SACRewardWrapper", "VisionLanguageWrapper", "VisionOnlyWrapper"]


def __getattr__(name: str):
    if name == "VisionOnlyWrapper":
        from env.wrappers.vision_only import VisionOnlyWrapper

        return VisionOnlyWrapper
    if name == "VisionLanguageWrapper":
        from env.wrappers.vision_language import VisionLanguageWrapper

        return VisionLanguageWrapper
    if name == "SACRewardWrapper":
        from env.wrappers.sac_reward import SACRewardWrapper

        return SACRewardWrapper
    raise AttributeError(name)
