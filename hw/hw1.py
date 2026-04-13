import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


x = np.array([
    [3, 9, 2],
    [6, 9, 1],
    [7, 7, 7],
    [8, 6, 4],
    [1, 0, 8]
])

# target values
y = np.array([19, 19, 10, 11, -3])

model = LinearRegression()
model.fit(x, y)

y_pred = model.predict(x)

rmse = np.sqrt(mean_squared_error(y, y_pred))

print("Weights (w1, w2, w3):", model.coef_)
print("Intercept(w0):", model.intercept_)
print("RMSE:", rmse)

x_test = np.array([[3,3,5]])
y_test_pred = model.predict(x_test)
print("Predicted value for x_test [3,3,5]:", y_test_pred)
