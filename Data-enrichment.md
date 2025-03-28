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
final_data, _ = populate_recipients(_recipients=recipients,
                                    model=model,
                                    target_columns=target_columns,
                                    recipient_columns=RECIPIENT_COLUMNS,
                                    donor_columns=DONOR_COLUMNS,
                                    age_map=AGE_BIN_MAP_PL)
```

This approach provides high-fidelity data with high variability but requires sufficient computational resources.

## NOTE

As it is now it is a very lengthy process, very. 

# Equivalency classes

The code provided below is what originally was used for data merging:

```python
import pandas as pd
from tqdm import tqdm

from synthwave.utils.eusilc.general import _age_min_max, typer, _get_ci, _health_band

_commons = [
    'indicator_sex',
    'ordinal_age_band',
    'age_band_min',
    'age_band_max',

    'ordinal_health',
    'ordinal_limitations_health',
    'indicator_is_long_term_sick',

    'ordinal_education',
    "category_health_band",

    'category_region',
]

eusilc = pd.read_csv(DATA_PATH_EU_SILC + "2022_PL_adults_imputed.csv").drop(columns=["Unnamed: 0", ".id", ".imp"])

eusilc['ordinal_age_band'] = pd.cut(x=eusilc['ordinal_age'],
                                    bins=[15, 17, 19, 24, 29, 34, 39, 44, 49,
                                          54, 59, 64, 69, 74, 79, 84, 120],
                                    labels=['15-17', '18-19', '20-24', '25-29',
                                            '30-34', '35-39', '40-44', '45-49',
                                            '50-54', '55-59', '60-64', '65-69',
                                            '70-74', '75-79', '80-84', '85+'],
                                    include_lowest=True)

eusilc["ordinal_education"] = (eusilc["category_education_level"] // 100).astype("uint8[pyarrow]")

eusilc[["age_band_min", "age_band_max"]] = eusilc['ordinal_age_band'].map(_age_min_max)
eusilc["ordinal_health_band"] = eusilc.apply(_get_ci, axis=1).map(_health_band)

eusilc = typer(eusilc[_commons + ["id_person"] ].drop_duplicates().reset_index())

ehis = pd.read_csv(DATA_PATH_EHIS + 'PL_Anonymisation.csv',
                   delimiter=";",
                   usecols=["SEX", "AGE", "REGION", "DEG_URB", "BIRTHPLACE",
                            "HATLEVEL",
                            "MAINSTAT", "FT_PT", "JOBSTAT", "JOBISCO", "HS1",
                            "HS2", "HS3", "BM1", "BM2",
                            "MH1A", "MH1B", "MH1C", "MH1D", "MH1E", "MH1F",
                            "MH1G", "MH1H"])
# Lowest age bracket might or might not be needed here

ehis["REGION"] = ehis["REGION"] // 10
# group the regions into NUTS1 categories

ehis = ehis.rename(columns={"SEX": "indicator_sex",
                            "AGE": "ordinal_age_band",
                            "REGION": "category_region",
                            "HATLEVEL": "ordinal_education",
                            "HS1": "ordinal_health",
                            "HS2": "indicator_is_long_term_sick",
                            "HS3": "ordinal_limitations_health",
                            "BM1": "ordinal_bmi_height",
                            "BM2": "ordinal_bmi_weight",
                            "MH1A": "ordinal_mental_health_a",
                            "MH1B": "ordinal_mental_health_b",
                            "MH1C": "ordinal_mental_health_c",
                            "MH1D": "ordinal_mental_health_d",
                            "MH1E": "ordinal_mental_health_e",
                            "MH1F": "ordinal_mental_health_f",
                            "MH1G": "ordinal_mental_health_g",
                            "MH1H": "ordinal_mental_health_h",
                            })

_ordinals = ["ordinal_mental_health_a", "ordinal_mental_health_b", "ordinal_mental_health_c", "ordinal_mental_health_d",
             "ordinal_mental_health_e", "ordinal_mental_health_f", "ordinal_mental_health_g", "ordinal_mental_health_h",
             "ordinal_education", "ordinal_health", "ordinal_limitations_health", "ordinal_bmi_height", "ordinal_bmi_weight"]
ehis[_ordinals] = ehis[_ordinals].astype("uint8[pyarrow]")

_cats = ["category_region"]
ehis[_cats] = ehis[_cats].astype("uint8[pyarrow]")

ehis = ehis.replace({'indicator_sex': {1: True, 2: False},
                     "indicator_is_long_term_sick": {1: True, 2: False}
                     }).astype({'indicator_sex': "bool[pyarrow]",
                                "indicator_is_long_term_sick": "bool[pyarrow]"
                                }).reset_index(drop=True)

ehis = ehis.replace({-3: pd.NA, -1: pd.NA}).dropna().reset_index(drop=True)

ehis[["age_band_min", "age_band_max"]] = ehis['ordinal_age_band'].map(_age_min_max)
ehis = typer(ehis)

ehis["category_health_band"] = ehis.apply(_get_ci, axis=1).map(_health_band)
ehis = ehis[_commons]

_df = eusilc.merge(ehis, how="left", on=[
    'indicator_sex',
    'indicator_is_long_term_sick',
    'category_region',
    "category_health_band",
], copy=False)

_targets = {'ordinal_education': 2,
            'ordinal_health': 1,
            'ordinal_limitations_health': 1}

for _k, _v in tqdm(_targets.items()):
    _df["deviation_" + _k] = _df.apply(lambda x: _ordinal(x, _k, deviation_limit=_v), axis=1).astype("uint8[pyarrow]")
    _df = _df.drop(columns=[_k + "_x", _k + "_y"])

_df["deviation_ordinal_age_band"] = _df.apply(_age_band, axis=1)
_df = _df.drop(columns=["ordinal_age_band_x", "ordinal_age_band_y", "age_band_max_x", "age_band_max_y", "age_band_min_x", "age_band_min_y"])

_to_drop = []

for _c in _df.columns:
    if _c.startswith("deviation_"):
        _to_drop.append(_c)

_df["equivalency_class"] = _df[_to_drop].sum(axis=1)
_df = _df.drop(columns=_to_drop)

def _returner(_x):
    _t = _x["equivalency_class"].ge(100)
    if _t.all():
        return _x.sample(1) # doesn't matter
    else:
        return _x[~_t].sample(1)


_df = _df.sort_values(["equivalency_class"], ascending=True).groupby('id_person').apply(lambda x: _returner(x)).reset_index(drop=True)
_df.loc[_df["equivalency_class"].ge(100), "equivalency_class"] = pd.NA

_df["indicator_failed_household"] = False
_df.loc[_df["id_household"].isin(_df[_df["equivalency_class"].isna()]["id_household"].unique()), "indicator_failed_household"] = True

_integers = {
    "count", "min", "max", "max"
}
_p = ["10%", "20%", "25%", "30%", "40%", "50%", "60%", "70%", "75%", "80%",
      "90%"]

_types = {}

for _c in ["Age", "Weight", "Height", "Education", "Self-perceived health",
           "Health limitations"]:
    _types = _types | {(_c, _i): int for _i in _integers} | {(_c, _i): int for
                                                             _i in _p}

(_df.
 rename(columns={"indicator_sex": "Sex",
                 "indicator_is_long_term_sick": "Long-term sick",
                 "indicator_failed_household": "From failed household",
                 'ordinal_age': 'Age',
                 'ordinal_bmi_weight': 'Weight',
                 "ordinal_bmi_height": "Height",
                 "ordinal_education": "Education",
                 "ordinal_health": "Self-perceived health",
                 "ordinal_limitations_health": "Health limitations"}).
 astype({'Sex': str, "Long-term sick": str, "From failed household": str}).
 replace({'Sex': {"True": "Male", "False": "Female"},
          'Long-term sick': {"True": "Yes", "False": "No"},
          'From failed household': {"True": "Yes", "False": "No"}}).
 #drop_duplicates().
 groupby(["Sex", "Long-term sick", "From failed household"])[
     ["Age", "Weight", "Height", "Education", "Self-perceived health",
      "Health limitations", "ordinal_urbanization"]].
 describe([.1, .2, .25, .3, .4, .6, .7, .75, .8, .9]).
 astype(_types).
 drop([('Weight', 'count'), ('Height', 'count'), ('Education', 'count'),
       ('Self-perceived health', 'count'), ('Health limitations', 'count')] + [
          ("Education", _i) for _i in
          ["10%", "20%", "30%", "40%", "60%", "70%", "80%",
           "90%"]] + [('Self-perceived health', _i) for _i in _p] + [
          ('Health limitations', _i) for _i in _p], axis=1).
 T)
```
The main idea behind this approach is to search not only for exact key matches but also for neighbours in some vicinity. Unfortunately, this results in very repetitive donor data (that could be mitigated to a certain degree), and also certain population groups in EU-SILC data simply don't have corresponding counterparts in the EHIS table. 


# Other
Conventional classification/regression models were not successful in this task. 