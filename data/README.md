# Data acquisition and usage

This project uses the 891 labeled passengers from the Titanic machine-learning dataset. The original implementation obtained the CSV from the [Data Science Dojo dataset repository](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv). The [Kaggle Titanic competition data page](https://www.kaggle.com/competitions/titanic/data) is another source of the labeled training set.

The Data Science Dojo repository does not display an explicit dataset redistribution license. The [Kaggle competition rules](https://www.kaggle.com/competitions/titanic/rules) limit access and use to the competition and non-commercial academic or educational purposes and restrict redistribution of competition data. Review the terms of the source through which you obtain the data and obtain any necessary permission before republishing it.

## Local setup

1. Obtain the labeled Titanic training CSV from an authorized source under its applicable terms.
2. Save it as `data/raw/titanic.csv`. For the Kaggle download, rename `train.csv` to `titanic.csv`.
3. Run `python -m titanic_ml.eda` followed by `python -m titanic_ml.modeling` from the project root.

The expected columns are `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin` and `Embarked`. The loader checks the required schema and unique passenger IDs.

The raw and processed passenger-level CSVs, test predictions, and row-level missingness plots are kept local and excluded by `.gitignore`. The repository includes aggregate reports and the trained logistic-regression demonstration pipeline (learned parameters and preprocessing statistics) to support an educational dashboard without distributing individual passenger records.

The MIT license applies to the project's original source code and documentation. It does not grant any rights to the third-party dataset. The dataset, model, and reports are included or used here for an educational demonstration subject to the applicable data-source terms.
