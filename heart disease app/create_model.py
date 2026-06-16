from sklearn.linear_model import LogisticRegression
import numpy as np
import pickle

# Dummy dataset with 13 features
X = np.array([
    [52,1,0,125,212,0,1,168,0,1.0,2,2,3],
    [43,0,1,140,250,1,0,150,1,2.3,1,0,2],
    [60,1,2,145,300,0,1,130,1,3.5,0,2,3],
    [48,0,0,130,220,0,1,170,0,0.5,2,0,2],
    [55,1,1,135,260,1,0,140,1,2.0,1,1,3]
])

# Labels
y = np.array([0,1,1,0,1])

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save model
pickle.dump(model, open("heart_model.pkl", "wb"))

print("Model created successfully!")