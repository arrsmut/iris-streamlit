import joblib


def predict_species(features):
    model = joblib.load("model.joblib")
    prediction = model.predict([features])
    species_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}

    return species_names[prediction[0]]