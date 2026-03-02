import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

m = 100
X = 6 * np.random.rand(m, 1) - 5
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# линейная
lin = LinearRegression()
lin.fit(X, y)

# полиномиальная
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

lin_poly = LinearRegression()
lin_poly.fit(X_poly, y)

# график
plt.scatter(X, y)
plt.plot(X, lin.predict(X), color="red")
plt.plot(X, lin_poly.predict(X_poly), color="green")
plt.show()

print("Intercept:", lin_poly.intercept_)
print("Coef:", lin_poly.coef_)