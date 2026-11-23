import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score


SEED = 67
df = pd.read_csv("dataset_target_candidate.csv")
df=pd.DataFrame.dropna(df,axis=0,how='any')
X = df.drop(columns=["koi_pdisposition"]).values
y = df["koi_pdisposition"].values
print(df["koi_pdisposition"].value_counts())
# 70% train, 15% val, 15% test 
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)
#classifier candidates
candidates = {
    "KNN10": KNeighborsClassifier(n_neighbors=10),
    "KNN50": KNeighborsClassifier(n_neighbors=50),
    "KNN100": KNeighborsClassifier(n_neighbors=100),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest - 100 estimators": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "Gradient Boost": HistGradientBoostingClassifier(random_state=SEED),
}



results = {}

for name, model in candidates.items():
    # Train
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    val_preds = model.predict(X_val)
    acc = accuracy_score(y_val, val_preds)
    f1 = f1_score(y_val, val_preds, average="weighted")
    
    results[name] = (model, f1)
    print(f"{name:15s} | Val Accuracy: {acc:.4f} | Val F1: {f1:.4f}")

# Pick winner based on validation F1-score
best_name = max(results, key=lambda k: results[k][1])
winner_model = results[best_name][0]

# Single final check on the untouched test set
test_preds = winner_model.predict(X_test)
print(f"\nWinner: {best_name}")
print(f"Final Test Accuracy: {accuracy_score(y_test, test_preds):.4f}")
print(f"Final Test F1:       {f1_score(y_test, test_preds, average='weighted'):.4f}")