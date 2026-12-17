# Berlin allotment geometries

© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). This extract is available under the [Open Database Licence 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The code licence applies separately.

The compressed JSON contains the allotment features used in this experiment. Source is [Geofabrik’s Berlin extract](https://download.geofabrik.de/europe/germany/berlin.html) at 2026-12-16 21:21:18 UTC. The filter selects ways and relations tagged `landuse=allotments` with at least one node inside 13.25–13.55° E and 52.44–52.58° N. It keeps the feature IDs and coordinates, plus member way references and roles. It omits contributor details and unrelated tags.

The original experiment used 646 ways and 23 relations. The model script rasterises valid way polygons and outer rings individually. It does not reconstruct holes or stitch incomplete boundaries. This is an approximate reference for a comparison, unsuitable for decisions about a plot.
