What started as an additional tool to simulate mortality in microsimulations is now a package to generate synthetic populations based on a given sample. 

## Novelty
There are multiple `R` and `Python` packages available that allow for creation of synthetic data and synthetic populations in particular. To our best knowledge, however, they all are based on sampling from a pool of individuals rather than households. When this pool is artificial containing purely fictional individuals it's less of a problem, however, sampling from a real survey results in multiple clones of the same person as well as data disclosure. The latter makes the research difficult to reproduce as well as impossible to publish openly. Using individuals only also means the resulting data poorly reproduces the network household structure that is observed in real world.

We take a different approach here. There are several general household types that exist in the sample:
* one independent adult, no children
* one independent adult and one or more children aged 15 and below
* a couple living together, they can be married, cohabiting etc., again no children
* a couple the same as above and one or more children aged 15 and below
* one adult and one or more adults who can be children 16+, elderly parents, tenants and such
* a couple and one or more adults of the same kind as right above

Each of the groups now can be formatted as a table where every entry is a full household record, which then is passed to a CTGAN instance for model training and data generation. This way we can keep all those intra-household correlations within the artificial population.

# Supported countries
## UK
### 2011

This dataset is based on Wave 1 Understanding Society sample and validated/annealed by the Census microsample and the Annual survey of hours and earnings for 2011. 

## Poland
### 2011

This part is based on the EU-SILC sample enriched with EHIS health components.
