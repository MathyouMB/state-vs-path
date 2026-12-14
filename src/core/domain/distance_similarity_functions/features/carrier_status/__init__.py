"""Whether someone has the ball."""

from distance_similarity_functions.features.base import FeatureGroup

from .carrier_assigned import CarrierAssigned

CARRIER_STATUS = FeatureGroup("carrier_status", (CarrierAssigned(),))
