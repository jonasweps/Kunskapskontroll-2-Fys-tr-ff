# Ny jämförelsemodell med flera modeller

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Läs in data
df = pd.read_csv("iot_data.csv")

# Datatyper
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce")
df["alert"] = pd.to_numeric(df["alert"], errors="coerce")

# Rensa
df = df.dropna(subset=["timestamp", "temperature", "humidity", "alert"]).copy()
df["alert"] = df["alert"].astype(int)
df = df.sort_values("timestamp").reset_index(drop=True)

# Features och target
X = df[["temperature", "humidity"]]
y = df["alert"]

print("Antal rader i filen:", len(df))
print("Fördelning av alert-klasser:")
print(y.value_counts())
print()

if y.nunique() < 2:
    print("Datan innehåller bara en alert-klass.")
    print("Ni behöver både 0 och 1 i alert-kolumnen.")
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=3),
        "Logistic Regression": LogisticRegression(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=3)
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.append({"Model": name, "Accuracy": acc})

    results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)

    print("Jämförelse mellan modeller:")
    print(results_df.to_string(index=False))
    print()

    # Välj bästa modellen
    best_model_name = results_df.iloc[0]["Model"]
    best_model = models[best_model_name]
    best_model.fit(X_train, y_train)

    y_pred_best = best_model.predict(X_test)
    df["predicted_alert"] = best_model.predict(X)

    print("Bästa modell:", best_model_name)
    print("Accuracy:", accuracy_score(y_test, y_pred_best))
    print()
    print("Classification report:")
    print(classification_report(y_test, y_pred_best, zero_division=0))
    print("Confusion matrix:")
    cm = confusion_matrix(y_test, y_pred_best)
    print(cm)

    df.to_csv("data_with_alert_predictions.csv", index=False)

    # Dashboard
    real_alerts = df["alert"] == 1
    predicted_alerts = df["predicted_alert"] == 1

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        f"AI-analys av IoT-data | Bästa modell: {best_model_name} | Accuracy: {accuracy_score(y_test, y_pred_best):.2f}",
        fontsize=14
    )

    axes[0, 0].plot(df["timestamp"], df["temperature"], label="Temperature")
    axes[0, 0].scatter(df.loc[real_alerts, "timestamp"], df.loc[real_alerts, "temperature"], label="Actual alert", marker="x", s=80)
    axes[0, 0].set_title("Temperatur över tid")
    axes[0, 0].set_xlabel("Tid")
    axes[0, 0].set_ylabel("Temperatur")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(df["timestamp"], df["humidity"], label="Humidity")
    axes[0, 1].scatter(df.loc[real_alerts, "timestamp"], df.loc[real_alerts, "humidity"], label="Actual alert", marker="x", s=80)
    axes[0, 1].set_title("Luftfuktighet över tid")
    axes[0, 1].set_xlabel("Tid")
    axes[0, 1].set_ylabel("Luftfuktighet")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].scatter(df.loc[~predicted_alerts, "temperature"], df.loc[~predicted_alerts, "humidity"], label="Predicted: No alert")
    axes[1, 0].scatter(df.loc[predicted_alerts, "temperature"], df.loc[predicted_alerts, "humidity"], label="Predicted: Alert", marker="x", s=100)
    axes[1, 0].set_title("Predikterade alerts")
    axes[1, 0].set_xlabel("Temperatur")
    axes[1, 0].set_ylabel("Luftfuktighet")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No alert", "Alert"])
    disp.plot(ax=axes[1, 1], colorbar=False)
    axes[1, 1].set_title("Confusion matrix")

    plt.tight_layout()
    plt.savefig("ai_alert_dashboard.png")
    plt.show()