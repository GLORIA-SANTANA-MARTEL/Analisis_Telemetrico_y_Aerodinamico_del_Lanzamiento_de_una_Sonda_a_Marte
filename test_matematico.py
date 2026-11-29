
# TEST GAUSS

from numpy import array
from scipy.linalg import solve
from fichero_matematico import my_Gauss


def Test_Gauss():

    # Sistema de ejemplo
    A = array([[1, 1, 1],
               [1, -1, -1],
               [1, -1, 1]])
    b = array([1, 2, 3])
    x = my_Gauss(A, b)
    xsol = array([1.5, -1., 0.5])

    print("my Error =", xsol - x)
    print("scipy Error =", xsol - solve(A, b))

    # Sistema real del proyecto
    A = array([[1, 1, 1],
               [1, 1, -1],
               [1, -2, 0]])
    b = array([50000, 15000, 0])
    x = my_Gauss(A, b)
    xsol = array([65000/3, 32500/3, 17500])  # Fracciones para evitar errores de redondeo

    print("\nmy Error =", xsol - x)
    print("scipy Error =", xsol - solve(A, b))


if __name__ == "__main__":
    Test_Gauss()
