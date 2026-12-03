import numpy as np
from fichero_matematico import my_Gauss, my_LU, my_Jacobi, my_GaussSeidel, my_Vandermonde, my_regression_vandermonde, my_polynomial, my_trapecio_compuesto, my_interpolante, my_derivative, my_newton, my_secante, my_bisection
from numpy import array
from numpy.linalg import solve, norm

# 1.TEST RESOLUCION DE SISTEMAS LINEALES

## DIRECTOS

def Test_direct():

    # Sistema real del proyecto
    A = array([[1, 1, 1],
               [1, 1, -1],
               [1, -2, 0]])

    b = array([50000, 15000, 0])

    xsol = array([65000/3, 32500/3, 17500])

    x1 = my_Gauss(A.copy(),b.copy())
    x2 = my_LU(A,b)
    xscipy = solve(A,b)

    print("SISTEMA REAL DEL PROYECTO")
    print("Gauss solution: x =", x1)
    print("Gauss Error =", xsol-x1)
    comprobar(x1, xscipy, xsol)

    print("\nLU solution: x =", x2)
    print("LU Error =", xsol-x2)
    comprobar(x2, xscipy, xsol)

    print("\nScipy solution: x =", xscipy)
    print("Scipy Error =", xsol-xscipy)


    # Sistema de prueba
    A = array([[ 9,  2, -1,  0],
                [ 2, 12,  3, -2],
                [-1,  3, 11,  1],
                [ 0, -2,  1,  7]])

    b = array([22, -23, 6, 33])

    xsol = array([3, -2, 1, 4])

    x1 = my_Gauss(A.copy(),b.copy())
    x2 = my_LU(A,b)
    xscipy = solve(A,b)

    print("\n\nSISTEMA DE PRUEBA")
    print("Gauss solution: x =", x1)
    print("Gauss Error =", xsol-x1)
    comprobar(x1, xscipy, xsol)

    print("\nLU solution: x =", x2)
    print("LU Error =", xsol-x2)
    comprobar(x2, xscipy, xsol)

    print("\nScipy solution: x =", xscipy)
    print("Scipy Error =", xsol-xscipy)


## TEST ITERATIVOS

def Test_iterative():

    # Sistema de prueba
    A = array([[ 9,  2, -1,  0],
                [ 2, 12,  3, -2],
                [-1,  3, 11,  1],
                [ 0, -2,  1,  7]])

    b = array([22, -23, 6, 33])

    xsol = array([3, -2, 1, 4])

    x1 = my_Jacobi(A,b)
    x2 = my_GaussSeidel(A,b)
    xscipy = solve(A,b)

    print("\nJacobi solution: x =", x1)
    print("Jacobi Error =", xsol-x1)
    comprobar(x1, xscipy, xsol)

    print("\nGauss-Seidel solution: x =", x2)
    print("Gauss-Seidel Error =", xsol-x2)
    comprobar(x2, xscipy, xsol)

    print("\nScipy solution: x =", xscipy)
    print("Scipy Error =", xsol-xscipy)

### COMPROBACIONES

TOLERANCIA_TEST = 1e-8  # [adimensional] diferencia máxima admitida respecto a SciPy / error máximo admitido

def comprobar(x_user, x_scipy, xsol, tol=TOLERANCIA_TEST):
    # Imprime los veredictos de un método propio frente a SciPy.
    # No modifica nada: solo compara x_user, x_scipy y xsol.

    err_user = xsol - x_user
    err_scipy = xsol - x_scipy

    # ¿La solución coincide con la de SciPy?
    if np.allclose(x_user, x_scipy, rtol=0, atol=tol):
        print("   -> SOLUCIÓN CORRECTA")
    else:
        print("   -> SOLUCIÓN INCORRECTA")

    # ¿El error coincide con el de SciPy?
    if np.allclose(err_user, err_scipy, rtol=0, atol=tol):
        print("   -> ERROR CORRECTO")
    else:
        print("   -> ERROR INCORRECTO")

    # ¿El error es menor que la tolerancia?
    if np.max(np.abs(err_user)) < tol:
        print("   -> ERROR DENTRO DE LOS LÍMITES")
    else:
        print("   -> ERROR FUERA DE LOS LÍMITES")


# 2. TEST REGRESION LINEAL

##TEST VANDERMONDE
def Test_vandermonde(): 
    x = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8]) # Vector de entrada: voltajes reales del tubo Pitot
    M = len(x) # Número de filas: cantidad de puntos experimentales (6)
    N = 2  ## Grado + 1 (número de coeficientes: x^0 y x^1), 
    A = my_Vandermonde(x, N, M) #Matriz calculada con nuestra función
    Asol = np.vander(x, N, increasing=True) # Matriz exacta de referencia con NumPy (increasing=True ordena de x^0 a x^(N-1))
    if norm(Asol - A) < 1e-15:  #es nuestro cero
        print("Test Vandermonde: CORRECTO") #si coinciden
    else:
        print("Test Vandermonde: ERROR") #no coinciden

  
##TEST REGRESION VANDERMONDE
def Test_regression_vandermonde():
    x = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8])
    y = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3])
    N = 2
    w = my_regression_vandermonde(x, y, N)
    wsol = np.polyfit(x, y, N-1)[::-1]  # NumPy devuelve los coeficientes en orden descendente, por lo que se invierte
    if norm(wsol - w) < 1e-12: # Norma de la diferencia: si es menor que 1e-12, los coeficientes coinciden, # Se usa 1e-12 por los pequeños redondeos de cálculo frente a NumPy
        print("Test Regresion Vandermonde: CORRECTO")
    else:
        print("Test Regresion Vandermonde: ERROR")


##TEST POLINOMIAL
def Test_polynomial():
    w= np.array([1,2,3]) #Polinomio: 1 + 2*x + 3*x^2
    x= 2.0
    valor= my_polynomial(w, x) # 1+4+12=17
    val_exacto= 17.0
    if abs(valor - val_exacto) < 1e-12:
        print("Test Polynomial: CORRECTO")
    else:
        print("Test Polynomial: ERROR") 


## TEST INTEGRACIÓN (Regla del Trapecio)
def Test_integration():
    # Si integramos f(x) = x entre 0 y 2, el área exacta es 2.0
    x = np.linspace(0, 2, 100)
    y = x
    resultado = my_trapecio_compuesto(x, y)
    esperado = 2.0
    if abs(resultado - esperado) < 1e-2:
        print("Test Integración: CORRECTO")
    else:
        print("Test Integración: ERROR")


## TEST DERIVACIÓN
def Test_derivative():
    x = np.linspace(0,10,100)
    y = x**2
    dydx_resultado = my_derivative(x,y)
    dydx_esperado = 2*x
    #Se excluye el primer y el último punto, donde la derivada usa diferencias más aproximadas y calcula la magnitud total del error
    if norm(dydx_resultado[1:-1] - dydx_esperado[1:-1]) < 1e-2: 
        print("Test Derivative: CORRECTO")
    else:
        print("Test Derivative: ERROR")


## TEST NEWTON
def Test_newton():
    f = lambda x : x**2 - 4
    dfdx = lambda x : 2*x
    raiz_resultado = my_newton(f, dfdx, 3)
    raiz_esperado = 2
    if abs(raiz_resultado - raiz_esperado) < 1e-12:
        print("Test Newton: CORRECTO")
    else:
        print("Test Newton: ERROR")


## TEST SECANTE
def Test_secante():
    f = lambda x : x**2 - 4
    raiz_secante = my_secante(f,1,3)
    raiz_actual = 2
    if abs(raiz_secante-raiz_actual) < 1e-12:
        print("Test Secante: CORRECTO")
    else:
        print("Test Secante: ERROR")


## TEST BISECCIÓN
def Test_bisection():
    f = lambda x : x**2 - 4
    raiz_biseccion= my_bisection(f,0,3)
    raiz_solucion = 2
    if abs(raiz_biseccion - raiz_solucion) < 1e-12:
        print("Test Bisection: CORRECTO")
    else:
        print("Test Bisection: ERROR")



# EJECUCION
if __name__ == "__main__":
    Test_direct()
    Test_iterative()
    Test_vandermonde()
    Test_regression_vandermonde()
    Test_polynomial()
    Test_integration()
    Test_derivative()
    Test_newton()
    Test_secante()
    Test_bisection()