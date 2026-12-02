
from numpy import array
from numpy.linalg import solve, norm
from fichero_matematico import my_Gauss, my_LU, my_Jacobi, my_GaussSeidel, 

# 1.TEST RESOLUCION DE SISTEMAS LINEALES

## TEST DIRECTOS

def Test_direct():

    # Sistema de prueba
    A = array([[10, -1,  2,  0],
               [-1, 11, -1,  3],
               [ 2, -1, 10, -1],
               [ 0,  3, -1,  8]])

    b = array([6, 25, -11, 15])

    xsol = array([1, 2, -1, 1])

    x1 = my_Gauss(A.copy(),b.copy())
    x2 = my_LU(A,b)
    xscipy = solve(A,b)

    print("SISTEMA DE PRUEBA")
    print("Gauss solution: x =", x1)
    print("Gauss Error =", xsol-x1)

    print("\nLU solution: x =", x2)
    print("LU Error =", xsol-x2)

    print("\nScipy solution: x =", xscipy)
    print("Scipy Error =", xsol-xscipy)


    # Sistema real del proyecto
    A = array([[1, 1, 1],
               [1, 1, -1],
               [1, -2, 0]])

    b = array([50000, 15000, 0])

    xsol = array([65000/3, 32500/3, 17500])

    x1 = my_Gauss(A.copy(),b.copy())
    x2 = my_LU(A,b)
    xscipy = solve(A,b)

    print("\n\nSISTEMA REAL DEL PROYECTO")
    print("Gauss solution: x =", x1)
    print("Gauss Error =", xsol-x1)

    print("\nLU solution: x =", x2)
    print("LU Error =", xsol-x2)

    print("\nScipy solution: x =", xscipy)
    print("Scipy Error =", xsol-xscipy)


## TEST ITERATIVOS

def Test_iterative():

    A = array([[10, -1,  2,  0],
               [-1, 11, -1,  3],
               [ 2, -1, 10, -1],
               [ 0,  3, -1,  8]])

    b = array([6, 25, -11, 15])

    xsol = array([1, 2, -1, 1])

    x1 = my_Jacobi(A,b)
    x2 = my_GaussSeidel(A,b)
    xscipy = solve(A,b)

    print("\nJacobi solution: x =", x1)
    print("Jacobi Error =", xsol-x1)

    print("\nGauss-Seidel solution: x =", x2)
    print("Gauss-Seidel Error =", xsol-x2)

    print("\nScipy solution: x =", xscipy)
    print("Scipy Error =", xsol-xscipy)


# EJECUCION

if __name__ == "__main__":
    Test_direct()
    Test_iterative()



# 2. TEST REGRESION 