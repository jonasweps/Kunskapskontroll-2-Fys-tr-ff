# Ny AI predikteringsmodell

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. Läs in data från CSV-filen
# --------------------------------------------------
# Filen innehåller:
# timestamp, device_id, temperature, humidity, alert
df = pd.read_csv("iot_data.csv")

# --------------------------------------------------
# 2. Konvertera kolumner till rätt datatyper
# --------------------------------------------------
# timestamp är Unix-tid i sekunder och görs om till datum/tid
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

# temperature, humidity och alert görs om till numeriska värden
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce")
df["alert"] = pd.to_numeric(df["alert"], errors="coerce")

# --------------------------------------------------
# 3. Rensa bort ogiltiga rader
# --------------------------------------------------
# Om någon rad saknar viktig data tas den bort
df = df.dropna(subset=["timestamp", "temperature", "humidity", "alert"]).copy()

# Säkerställ att alert blir heltal, t.ex. 0 eller 1
df["alert"] = df["alert"].astype(int)

# Sortera datan i tidsordning
df = df.sort_values("timestamp").reset_index(drop=True)

# --------------------------------------------------
# 4. Välj input (features) och facit (target)
# --------------------------------------------------
# Features = det modellen får som indata
X = df[["temperature", "humidity"]]

# Target = det modellen ska försöka förutsäga
y = df["alert"]

# --------------------------------------------------
# 5. Skriv ut grundläggande information om datan
# --------------------------------------------------
print("Antal rader i filen:", len(df))
print()
print("Fördelning av alert-klasser:")
print(y.value_counts())
print()
print("Första timestamp:", df["timestamp"].min())
print("Sista timestamp:", df["timestamp"].max())
print("Tidsintervall:", df["timestamp"].max() - df["timestamp"].min())
print()

# --------------------------------------------------
# 6. Kontrollera att det finns minst två klasser
# --------------------------------------------------
# För klassificering behövs både 0 och 1 i alert-kolumnen
if y.nunique() < 2:
    print("Datan innehåller bara en alert-klass.")
    print("Ni behöver både 0 och 1 i alert-kolumnen för att kunna träna modellen.")

else:
    # --------------------------------------------------
    # 7. Dela upp datan i träningsdata och testdata
    # --------------------------------------------------
    # 70 % används för träning
    # 30 % används för test
    # stratify=y gör att fördelningen mellan 0 och 1 blir liknande i båda delarna
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # --------------------------------------------------
    # 8. Skapa och träna modellen
    # --------------------------------------------------
    # Decision Tree är enkel att förstå och bra för denna typ av uppgift
    model = DecisionTreeClassifier(random_state=42, max_depth=3)
    model.fit(X_train, y_train)

    # --------------------------------------------------
    # 9. Testa modellen på testdatan
    # --------------------------------------------------
    # Här utvärderas modellen på data den inte tränats på
    y_pred_test = model.predict(X_test)

    # Beräkna accuracy och confusion matrix
    acc = accuracy_score(y_test, y_pred_test)
    cm = confusion_matrix(y_test, y_pred_test)

    print("Accuracy:", acc)
    print()
    print("Classification report:")
    print(classification_report(y_test, y_pred_test, zero_division=0))
    print("Confusion matrix:")
    print(cm)
    print()

    # --------------------------------------------------
    # 10. Gör prediktioner på hela datasetet
    # --------------------------------------------------
    # Detta används för visualisering och export
    df["predicted_alert"] = model.predict(X)

    # Lägg till textetiketter för tydlighet
    df["alert_text"] = df["alert"].map({0: "No alert", 1: "Alert"})
    df["predicted_alert_text"] = df["predicted_alert"].map({0: "No alert", 1: "Alert"})

    # Markera om modellen hade rätt eller fel på varje rad
    df["prediction_correct"] = df["alert"] == df["predicted_alert"]

    # --------------------------------------------------
    # 11. Spara resultatet till en ny CSV-fil
    # --------------------------------------------------
    df.to_csv("data_with_alert_predictions.csv", index=False)
    print("Resultatet sparades i data_with_alert_predictions.csv")
    print()

    # --------------------------------------------------
    # 12. Visa eventuella felprediktioner i terminalen
    # --------------------------------------------------
    wrong_predictions = df[df["prediction_correct"] == False]

    print("Antal felprediktioner:", len(wrong_predictions))
    if len(wrong_predictions) > 0:
        print()
        print("Felprediktioner:")
        print(
            wrong_predictions[
                ["timestamp", "temperature", "humidity", "alert", "predicted_alert"]
            ].to_string(index=False)
        )
    else:
        print("Modellen predikterade rätt på alla rader i datasetet.")
    print()

    # --------------------------------------------------
    # 13. Skapa hjälpmasker till graferna
    # --------------------------------------------------
    real_alerts = df["alert"] == 1
    predicted_alerts = df["predicted_alert"] == 1
    wrong_mask = df["prediction_correct"] == False

    # --------------------------------------------------
    # 14. Skapa dashboard med fyra delar i samma figur
    # --------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Accuracy visas direkt i dashboardens titel
    fig.suptitle(
        f"AI Dashboard for IoT Alert Prediction | Accuracy: {acc:.2f}",
        fontsize=14
    )

    # ------------------------------------------
    # Graf 1: Temperatur över tid
    # ------------------------------------------
    axes[0, 0].plot(df["timestamp"], df["temperature"], label="Temperature")
    axes[0, 0].scatter(
        df.loc[real_alerts, "timestamp"],
        df.loc[real_alerts, "temperature"],
        label="Actual alert",
        marker="x",
        s=80
    )
    axes[0, 0].set_title("Temperatur över tid")
    axes[0, 0].set_xlabel("Tid")
    axes[0, 0].set_ylabel("Temperatur")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    # ------------------------------------------
    # Graf 2: Luftfuktighet över tid
    # ------------------------------------------
    axes[0, 1].plot(df["timestamp"], df["humidity"], label="Humidity")
    axes[0, 1].scatter(
        df.loc[real_alerts, "timestamp"],
        df.loc[real_alerts, "humidity"],
        label="Actual alert",
        marker="x",
        s=80
    )
    axes[0, 1].set_title("Luftfuktighet över tid")
    axes[0, 1].set_xlabel("Tid")
    axes[0, 1].set_ylabel("Luftfuktighet")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    # ------------------------------------------
    # Graf 3: Predikterade alerts
    # ------------------------------------------
    axes[1, 0].scatter(
        df.loc[~predicted_alerts, "temperature"],
        df.loc[~predicted_alerts, "humidity"],
        label="Predicted: No alert"
    )
    axes[1, 0].scatter(
        df.loc[predicted_alerts, "temperature"],
        df.loc[predicted_alerts, "humidity"],
        label="Predicted: Alert",
        marker="x",
        s=100
    )

    # Om några prediktioner blev fel markeras de extra tydligt
    if wrong_mask.any():
        axes[1, 0].scatter(
            df.loc[wrong_mask, "temperature"],
            df.loc[wrong_mask, "humidity"],
            label="Wrong prediction",
            marker="o",
            s=150,
            facecolors="none"
        )

    axes[1, 0].set_title("Predikterade alerts")
    axes[1, 0].set_xlabel("Temperatur")
    axes[1, 0].set_ylabel("Luftfuktighet")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    # ------------------------------------------
    # Graf 4: Confusion matrix
    # ------------------------------------------
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No alert", "Alert"]
    )
    disp.plot(ax=axes[1, 1], colorbar=False)
    axes[1, 1].set_title("Confusion matrix")

    plt.tight_layout()
    plt.savefig("ai_alert_dashboard.png")
    plt.show()

    # --------------------------------------------------
    # 15. Extra graf: Faktiska vs predikterade alerts över tid
    # --------------------------------------------------
    plt.figure(figsize=(14, 5))
    plt.plot(df["timestamp"], df["alert"], label="Actual alert")
    plt.plot(df["timestamp"], df["predicted_alert"], label="Predicted alert", linestyle="--")
    plt.title("Faktiska och predikterade alerts över tid")
    plt.xlabel("Tid")
    plt.ylabel("Alert (0 eller 1)")
    plt.yticks([0, 1])
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted_alerts.png")
    plt.show()