import math

from parcel import billable_weight
from settings import EXPRESS_FACTOR, INCLUDED_KG, PER_KG, ZONE_BASE


def price(zone, weight, express=False):
    if zone not in ZONE_BASE:
        raise KeyError(zone)
    extra = max(0, math.ceil(weight) - INCLUDED_KG)
    cost = ZONE_BASE[zone] + extra * PER_KG
    if express:
        cost *= EXPRESS_FACTOR
    return round(cost, 2)


def quote(zone, actual, size, express=False):
    weight = billable_weight(actual, *size)
    return price(zone, weight, express)


def cheapest(zones, weight):
    return min(zones, key=lambda zone: price(zone, weight))
