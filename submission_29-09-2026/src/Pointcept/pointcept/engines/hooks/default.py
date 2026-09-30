class HookBase:
    """Base class for trainer hooks (verbatim interface of Pointcept's HookBase).
    Only used as a base class of pointcept.models.modules.PointModel; none of
    these methods is called at inference."""

    trainer = None  # a reference to the trainer object, set by the trainer

    def before_train(self):
        pass

    def before_epoch(self):
        pass

    def before_step(self):
        pass

    def after_step(self):
        pass

    def after_epoch(self):
        pass

    def after_train(self):
        pass
