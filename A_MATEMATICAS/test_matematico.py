import numpy as np
from fichero_matematico import my_Gauss, my_LU, my_Jacobi, my_GaussSeidel, my_Vandermonde, my_regression_vandermonde, my_polynomial, my_sumas_riemann, my_trapecio_compuesto, my_simpson, my_interpolante, my_derivative, my_newton, my_secante, my_bisection
from numpy import array
from numpy.linalg import solve, norm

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

#TEST MATRIZ SINGULAR
def Test_matriz_singular():
    A = array([[1, 2], [2, 4]])  # segunda fila = 2 * primera => singular
    b = array([1, 2])
    try:
        my_Gauss(A, b)
        print("Test Matriz Singular: ERROR (no lanzó excepción)")
    except ValueError:
        print("Test Matriz Singular: CORRECTO")


# 2. TEST REGRESION LINEAL

##TEST VANDERMONDE
def Test_vandermonde(): 
    x = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8]) # Vector de entrada: voltajes reales del tubo Pitot
    M = len(x) # Número de filas: cantidad de puntos experimentales (6)
    N = 2  ## Grado + 1 (número de coeficientes: x^0 y x^1), 
    A = my_Vandermonde(x, N) #Matriz calculada con nuestra función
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


# 3.INTEGRACION NUMERICA:
##SUMAS DE RIEMANN
def Test_sumas_riemann():
    x= np.array([0, 1, 2, 3, 4]) 
    y= np.array([0, 1, 4, 9, 16])
    I_izquierda,I_derecha= my_sumas_riemann(x,y)
    I_izquierda_exacto= 14
    I_derecha_exacto= 30 
    if abs(I_izquierda - I_izquierda_exacto) < 1e-12 and abs(I_derecha - I_derecha_exacto) < 1e-12:
        print("Test Sumas Riemann: CORRECTO")
    else:
        print("Test Sumas Riemann: ERROR")

## TEST INTEGRACIÓN (Regla del Trapecio)
def Test_integration():
    # Si integramos f(x) = x entre 0 y 2, el área exacta es 2.0
    x = np.linspace(0, 2, 100)
    y = x
    resultado = my_trapecio_compuesto(x, y)
    esperado = 2.0
    if abs(resultado - esperado) < 1e-12:
        print("Test Integración: CORRECTO")
    else:
        print("Test Integración: ERROR")

## TEST SIMPSON #con vectores x,y sencillos
# x e y deben tener la misma longitud y ser de longitud impar
def Test_simpson():
    x= np.array([0, 1, 2, 3, 4])
    y= np.array([0, 1, 4, 9, 16])
    resultado= my_simpson(x,y)
    esperado= 21.333333333333332    
    if abs(resultado - esperado) < 1e-12:
        print("Test Simpson: CORRECTO") 
    else:
        print("Test Simpson: ERROR")


## TEST INTERPOLANTE ATMOSFERA
def Test_interpolante_atmosfera():

    altitudes = np.array([0, 5000, 10000])
    densidades = np.array([1.225, 0.736, 0.413])

    resultado = my_interpolante(altitudes, densidades, 7500)

    esperado = 0.5745

    if abs(resultado - esperado) < 1e-4:
        print("Test Interpolante Atmosfera: CORRECTO")
    else:
        print("Test Interpolante Atmosfera: ERROR")

def Test_interpolante_fuera_de_rango():
    altitudes = np.array([0, 5000, 10000])
    densidades = np.array([1.225, 0.736, 0.413])
    if my_interpolante(altitudes, densidades, 50000) == 0.413 and my_interpolante(altitudes, densidades, -100) == 1.225:
        print("Test Interpolante fuera de rango: CORRECTO")
    else:
        print("Test Interpolante fuera de rango: ERROR")



## TEST DERIVACIÓN
def Test_derivative():
    x = np.linspace(0, 10, 100)
    h = x[1] - x[0]
    y = x**2
    dydx_resultado = my_derivative(x, y)
    dydx_esperado = 2*x

    # Interior: la diferencia centrada es exacta para parábolas
    if norm(dydx_resultado[1:-1] - dydx_esperado[1:-1]) < 1e-10:
        print("Test Derivative interior: CORRECTO")
    else:
        print("Test Derivative interior: ERROR")

    # Extremos: la adelantada y la atrasada fallan exactamente h (orden 1)
    error_inicio = dydx_resultado[0] - dydx_esperado[0]   # esperado +h
    error_final = dydx_resultado[-1] - dydx_esperado[-1]  # esperado -h
    if abs(error_inicio - h) < 1e-9 and abs(error_final + h) < 1e-9:
        print("Test Derivative extremos: CORRECTO")
    else:
        print("Test Derivative extremos: ERROR")

    # Versión user: np.gradient debe dar lo mismo en malla uniforme
    if np.allclose(dydx_resultado, np.gradient(y, x), rtol=1e-12):
        print("Test Derivative vs np.gradient: CORRECTO")
    else:
        print("Test Derivative vs np.gradient: ERROR")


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
    if abs(raiz_biseccion - raiz_solucion) < 1e-9:
        print("Test Bisection: CORRECTO")
    else:
        print("Test Bisection: ERROR")



# EJECUCION
if __name__ == "__main__":
    Test_direct()
    Test_iterative()
    Test_vandermonde()
    Test_regression_vandermonde()
    Test_matriz_singular()
    Test_polynomial()
    Test_sumas_riemann()
    Test_integration()  
    Test_simpson()
    Test_interpolante_atmosfera()
    Test_interpolante_fuera_de_rango()
    Test_derivative()
    Test_newton()
    Test_secante()
    Test_bisection()