class ModelUnavailable(Exception):
    """The model could not be used: no key, an outage, or only replies that made no sense."""

    code = "model_unavailable"


class AllowanceUsed(ModelUnavailable):
    """The free allowance is used up for now. Trying again soon will not help."""

    code = "allowance_used"

    def __init__(self, message: str, seconds: float | None = None):
        super().__init__(message)
        self.seconds = seconds  # Until it can work again, if the provider said so.


class BadReply(ModelUnavailable):
    """Every reply to one request was unusable. Other requests can still work."""

    code = "bad_reply"

    def __init__(self, message: str, cut_off: bool = False):
        super().__init__(message)
        self.cut_off = cut_off  # The reply was too long, so asking for less can help.
