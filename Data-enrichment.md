# Problem

A typical issue dealing with population surveys is missing data. It is one thing though when a couple of fields are incomplete, such cases usually involve data imputation as a mitigation measure, but sometimes the data is just not there: no one asked for this. At the same time, the question in question is available elsewhere, for example, in another survey which, however, is not suitable for the main purpose of the project for some reason. Still, there is at least one viable solution for this.

# Solution

In the ideal case there are attributes in both tables with the same modalities that would allow for trivial data merging; provided 1-to-1 correspondence this is the only step that is actually needed to get the final dataset that is feature-complete. However, as it happens, real world data is less than perfect as discussed later in the text.

## Synthetic data approach

This problem is based on the fact EU-SILC dataset lacks certain individual health components which at the same time can be found in the EHIS survey data. There's a method to this madness:

1. Impute both datasets first
2. Train a CTGAN model to generate synthetic EHIS records
3. Keep generating data and merging it until the whole EU-SILC dataset is complete.

The code for this is lined out right below (for Poland only):

```python
import pandas as pd
import yaml

from importlib.resources import files

from synthwave.utils.yaml_metadata_validator import YAMLMetadataValidator
from synthwave.utils.eusilc.ehis.utils import pre_imputation, UnemploymentConstraint, build_model, MAPPER, populate_recipients

from synthwave.synthesizer.abstract.constraints import CustomConstraint

# here, DATA_PATH_EHIS and DATA_PATH_EU_SILC are locations of the corresponding datasets

MERGING_DATA = yaml.safe_load(files("synthwave.data.ehis").joinpath('merging.yaml').read_text())

pre_imputation(DATA_PATH_EHIS + 'PL_Anonymisation.csv')
```

Again, the imputation step is done by using a dedicated R script.

```python
ehis = pd.read_parquet(DATA_PATH_EHIS + 'PL_imputed_50x5.parquet').drop(columns=[".imp", ".id"], errors="ignore")

_cats = [_c for _c in ehis.columns if _c.startswith("category")]
ehis[_cats] = ehis[_cats].astype(int)

assert len(ehis[~UnemploymentConstraint.is_valid(("category_person_job_status", "indicator_person_full_time", "category_person_job_status2", "category_person_job_occupation", "category_person_job_nace"), ehis)]) == 0
# this part ensures the imputed values are correct at least in some way;

AGE_BIN_MAP_PL = {v:k for k,v in enumerate(sorted(ehis["ordinal_person_age"].astype(object).unique()))}
ehis["ordinal_person_age"] = ehis["ordinal_person_age"].map(AGE_BIN_MAP_PL).astype(int)
# for the purpose of anonymity EHIS age is provided as age bins, but is converted here to integers to indicate its ordinal nature

model = build_model(ehis, batch_size=100_000, total_epochs=1_000, cuda=True)

recipients = pd.read_csv(DATA_PATH_EU_SILC + "2022_PL_adults_imputed.csv").drop(columns=["Unnamed: 0", ".id", ".imp"])

target_columns = {k:YAMLMetadataValidator.build_name(v) for k, v in MAPPER.items() if k in MERGING_DATA["TARGETS"]}.values()

RECIPIENT_COLUMNS = ["indicator_sex",
                     "ordinal_age_band",
                     "category_region",
                     "ordinal_urbanization",
                     "indicator_is_local_born",
                     "ordinal_education",
                     "category_job_status_mapped",
                     "indicator_full_time",
                     "category_marital_status",
                     "ordinal_health",
                     "indicator_is_long_term_sick",
                     "ordinal_limitations_health",
                     "ordinal_bmi_height",
                     "ordinal_bmi_weight"
                     ]
DONOR_COLUMNS = ['indicator_person_sex',
                 'ordinal_person_age',
                 'category_person_region',
                 'ordinal_household_urbanization',
                 'category_person_country_birth',
                 'ordinal_person_education',
                 'category_person_job_status',
                 'indicator_person_full_time',
                 'category_person_legal_marital_status',
                 'ordinal_person_health',
                 'indicator_person_long_term_sick',
                 'ordinal_person_limitations_health',
                 'ordinal_person_height',
                 'ordinal_person_weight'
                 ]

# this is not the final version of the code that does full population
final_data = populate_recipients(_recipients=recipients,
                                 model=model,
                                 target_columns=target_columns,
                                 recipient_columns=RECIPIENT_COLUMNS,
                                 donor_columns=DONOR_COLUMNS,
                                 age_map=AGE_BIN_MAP_PL,
                                 total_iterations=10)
```

This approach provides high-fidelity data with high variability but requires sufficient computational resources.

