class ModelUnavailable(Exception):
    """The model could not be used: no key, an outage, or only replies that made no sense."""

    code = "model_unavailable"


class AllowanceUsed(ModelUnavailable):
    """The free allowance is used up for now. Trying again soon will not help."""

    code = "allowance_used"


class BadReply(ModelUnavailable):
    """Every reply to one request was unusable. Other requests can still work."""

    code = "bad_reply"
