from settings import MAX_KG

VOLUME_DIVISOR = 5000


def volumetric_weight(length, width, height):
    return length * width * height / VOLUME_DIVISOR


def billable_weight(actual, length, width, height):
    weight = max(actual, volumetric_weight(length, width, height))
    if weight > MAX_KG:
        raise ValueError("parcel too heavy")
    return weight
