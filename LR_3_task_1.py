import pickle
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt

input_file = 'data_singlevar_regr.txt'
data = np.loadtxt(input_file, delimiter=',')

X, y = data[:, :-1], data[:, -1]

num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)

plt.scatter(X_test, y_test, color='green')
plt.plot(X_test, y_pred, color='black', linewidth=3)
plt.show()

print("MAE:", sm.mean_absolute_error(y_test, y_pred))
print("MSE:", sm.mean_squared_error(y_test, y_pred))
print("R2:", sm.r2_score(y_test, y_pred))

with open("model.pkl", "wb") as f:
    pickle.dump(regressor, f)