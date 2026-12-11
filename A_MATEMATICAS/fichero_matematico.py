### Librerías de importación
from numpy import matmul, transpose
import numpy as np
from numpy.linalg import norm
from numpy.linalg import cond

#1.RESOLUCION DE SISTEMAS LINEALES

## Directos

#### Función de definición del pivote


def my_elegir_pivote(U, k, tol=1e-15):
    # Devuelve la fila (entre k y N-1) que debe ocupar la posición k.
    # Pivoteo parcial: elige la fila con mayor valor absoluto en la columna k.
    # No modifica U. Lanza ValueError si todos los candidatos son ~0 (singular).

    candidatos = np.abs(U[k:, k])        
    fila_relativa = np.argmax(candidatos)  
    if candidatos[fila_relativa] < tol:
        raise ValueError(f"Matriz singular: sin pivote válido en columna {k}")
    return k + fila_relativa            


### Gauss

def my_Gauss(A, b, tol_pivote=1e-15, tol_cond=1e12):
    # Resuelve A·x = b por eliminación gaussiana con pivoteo parcial.

    # No modifica A ni b. Lanza ValueError si A es singular.
    
    U = np.array(A, dtype=float)  
    c = np.array(b, dtype=float)
    N = len(c)

    if cond(A) > tol_cond:
        raise ValueError("Matriz mal condicionada")

    # Bucle justificado: el paso k usa la matriz ya transformada por el paso k-1
    for k in range(N):
        fila_pivote = my_elegir_pivote(U, k, tol_pivote)
        if fila_pivote != k:
            U[[k, fila_pivote], :] = U[[fila_pivote, k], :]
            c[[k, fila_pivote]] = c[[fila_pivote, k]]

        # Eliminación de todas las filas de debajo a la vez (sin bucle)
        multiplicadores = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(multiplicadores, U[k, k:])
        c[k + 1:] -= multiplicadores * c[k]

    # Bucle justificado: cada x[i] necesita los x posteriores ya calculados
    x = np.zeros(N)
    for i in range(N - 1, -1, -1):
        x[i] = (c[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x

### LU

def my_LU(A, b, tol_pivote=1e-15, tol_cond=1e12):
    # Resuelve A·x = b por factorización LU propia 
    L, U, orden = my_LU_factorizar(A, tol_pivote, tol_cond)
    return my_LU_resolver(L, U, orden, b)

def my_LU_factorizar(A, tol_pivote=1e-15, tol_cond=1e12):
    # Factoriza A en P·A = L·U con pivoteo parcial, sin modificar A.
    # Devuelve L (triangular inferior con unos en la diagonal), U (triangular superior) y orden, vector de enteros tal que A[orden] == L @ U.
    # Supone A cuadrada. Si es singular lanza ValueError.

    U = np.array(A, dtype=float)  
    N = U.shape[0]
    L = np.eye(N)                 # aquí se guardan los multiplicadores
    orden = np.arange(N)          # registra cómo se reordenan las filas

    if cond(A) > tol_cond:
        raise ValueError("Matriz mal condicionada")

    # Bucle justificado: el paso k usa la matriz ya transformada por el paso k-1
    for k in range(N):
        fila_pivote = my_elegir_pivote(U, k, tol_pivote)
        if fila_pivote != k:
            U[[k, fila_pivote], :] = U[[fila_pivote, k], :]
            orden[[k, fila_pivote]] = orden[[fila_pivote, k]]
            L[[k, fila_pivote], :k] = L[[fila_pivote, k], :k]

        # Multiplicadores de todas las filas de debajo, a la vez (sin bucle)
        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])
        U[k + 1:, k] = 0.0  # por construcción valen 0; evita restos de ~1e-17

    return L, U, orden

def my_LU_resolver(L, U, orden, b):
    # Resuelve A·x = b con la factorización P·A = L·U de my_LU_factorizar.
    # Dos pasos: L·y = b[orden] (hacia delante) y U·x = y (hacia atrás).
    # No modifica b. x sale en las unidades de la incógnita del sistema.

    N = len(b)
    b_ordenado = np.array(b, dtype=float)[orden]  
    # Bucles justificados: cada y[i] necesita los y anteriores y cada x[i]
    # necesita los x posteriores, así que no se pueden calcular a la vez
    y = np.zeros(N)
    for i in range(N):
        y[i] = b_ordenado[i] - np.dot(L[i, :i], y[:i])  # diagonal de L = 1

    x = np.zeros(N)
    for i in range(N - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x

## Iterativos

### Jacobi

def my_Jacobi(A,b,tol=1e-10, max_iter=100): 
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    D = np.diag(A)                    
    if np.any(np.abs(D) < 1e-15):
        raise ValueError("Cero en la diagonal: Jacobi no es aplicable")
    R = A - np.diagflat(D)              
    x = np.zeros(len(b))               
        # Bucle justificado: cada vuelta necesita la anterior
    for k in range(max_iter):
        xn = (b - R @ x) / D            # despejar cada incógnita, todas a la vez
        if norm(xn - x) <= tol * max(norm(xn), 1.0):   # tolerancia relativa
            return xn
        x = xn
    raise ValueError("Jacobi no converge: matriz probablemente no diagonalmente dominante")



### Gauss Seidel
def my_GaussSeidel(A, b, tol=1e-10, max_iter=100):
    # Igual que Jacobi, pero cada incógnita usa los valores YA actualizados en esta vuelta.
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    N = len(b)
    if np.any(np.abs(np.diag(A)) < 1e-15):
        raise ValueError("Cero en la diagonal: Gauss-Seidel no es aplicable")

    x = np.zeros(N)
    for k in range(max_iter):
        x_anterior = x.copy()           # copia (x_anterior = x no funcionaría: mismo array)
        # Bucle justificado: x[i] necesita los x[:i] recién calculados
        for i in range(N):
            # x[:i] ya son nuevos; x[i+1:] todavía son los de la vuelta anterior
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
        if norm(x - x_anterior) <= tol * max(norm(x), 1.0):
            return x
    raise ValueError("Gauss-Seidel no converge: matriz probablemente no diagonalmente dominante")    

  

#2.REGRESION LINEAL

## Vandermonde
def my_Vandermonde(x, N):
    x = np.array(x, dtype=float)
    return x[:, None] ** np.arange(N)

## Regression Vandermonde
def my_regression_vandermonde(x, y, N): 
    A = my_Vandermonde(x, N) 
    return my_Gauss(matmul(transpose(A), A), matmul(transpose(A), y))

## Polynomial
def my_polynomial(w, x):
    x = np.array(x, dtype=float)
    V = my_Vandermonde(x, len(w)) if x.ndim > 0 else x ** np.arange(len(w))
    return V @ w

# 3.INTEGRACION NUMERICA 1

## Sumas de Riemann (grado q=0, constantes): 
# Error O(dx): menos preciso que el trapecio 
def my_sumas_riemann(x, y):
    dx = x[1:] - x[:-1]  
    I_izquierda = np.sum(y[:-1] * dx) 
    I_derecha = np.sum(y[1:] * dx) 
    return I_izquierda, I_derecha 


##Regla del Trapecio (grado q=1, rectas) error de orden O(dx^2) 

###Trapecio compuesto 
def my_trapecio_compuesto(x, y):
    dx = x[1:] - x[:-1]  
    I_trapecio = np.sum ( (y[1:] + y[:-1]) * dx / 2 )
    return I_trapecio

###Trapecio acumulado 
# Devuelve el área acumulada hasta cada punto
def my_trapecio_acumulado(x, y):
    dx = x[1:] - x[:-1]  
    areas = (y[1:] + y[:-1]) * dx / 2  
    I_trapecio_acumulado = np.zeros (len(x)) 
    I_trapecio_acumulado[1:] = np.cumsum(areas) 
    return I_trapecio_acumulado


##Regla de Simpson (grado q=2, parábolas) 
def my_simpson(x,y):
    numero_subintervalos = len(x) - 1 
    # Simpson necesita un número par de intervalos 
    if numero_subintervalos % 2 != 0:
        raise ValueError("Número impar de intervalos, no se puede aplicar la regla de Simpson")
    dx = x[1:] - x[:-1] 
    subint1 = dx[0::2]       
    subint2 = dx[1::2] 
    y_izq = y[0:-2:2]  
    y_med = y[1:-1:2]  
    y_der = y[2::2]   

    areas_parabolas = ((subint1 + subint2) / 6) * ((2 - subint2 / subint1) * y_izq + ((subint1 + subint2) ** 2 / (subint1 * subint2)) * y_med + (2 - subint1 / subint2) * y_der) 
    I_simpson = np.sum(areas_parabolas)
    return I_simpson


# 4.INTERPOLACION 1D
def my_clip(x, minimo, maximo):
    return np.minimum(np.maximum(x, minimo), maximo)


def my_searchsorted(x_datos, x):
    # Nº de datos estrictamente menores que x (equivale a searchsorted por la izquierda).
    # Funciona con escalar o vector: se compara x contra todos los datos a la vez.
    return np.sum(np.asarray(x_datos) < np.asarray(x)[..., None], axis=-1)


def my_interpolante(x_datos, y_datos, x):
    # Interpolación lineal entre los puntos conocidos (satura en los extremos)
    x = my_clip(x, x_datos[0], x_datos[-1])

    i = my_searchsorted(x_datos, x) - 1
    i = my_clip(i, 0, len(x_datos) - 2)

    x1 = x_datos[i]
    x2 = x_datos[i + 1]

    y1 = y_datos[i]
    y2 = y_datos[i + 1]

    y = y1 + (x - x1) * (y2 - y1) / (x2 - x1)
    return y

# 5. DERIVACION NUMERICA 1D
# Diferencias finitas de segundo orden en todo el array
def my_derivative(x, y):
    dydx = np.zeros(len(x))
    h = x[1] - x[0]

    # Extremo inicial: diferencia adelantada de segundo orden
    dydx[0] = (-3*y[0] + 4*y[1] - y[2]) / (2*h)

    # Puntos interiores: diferencias centradas de segundo orden
    dydx[1:-1] = (y[2:] - y[:-2]) / (2*h)

    # Extremo final: diferencia atrasada de segundo orden
    dydx[-1] = (3*y[-1] - 4*y[-2] + y[-3]) / (2*h)

    return dydx


# 6.ECUACION NO LINEAL  busco las raices                                                 
##NEWTON
# Newton necesita un x0 cercano a la raíz y f'(x0) ≠ 0
def my_newton(f, dfdx, x0, tol=1e-10, max_iter=100):
    n_iter = 0
    x1 = x0
    dx = 1.0
    while abs(dx) >= tol and n_iter < max_iter:
        if dfdx(x1) == 0:
            raise ValueError("Derivada nula: Newton no aplicable desde este punto")
        n_iter += 1
        dx = -f(x1) / dfdx(x1)  #despeja el dx de la ec de la recta tg
        x1 = x1 + dx
    if abs(dx) >= tol:
        raise ValueError("Newton no converge en max_iter iteraciones")
    return x1

##SECANTE 
def my_secante(f, x0, x1, tol=1e-10, max_iter=100):
    n_iter = 0
    while abs(x1 - x0) >= tol and n_iter < max_iter:
        if f(x1) == f(x0):
            raise ValueError("f(x0) = f(x1): la secante es horizontal")
        n_iter += 1
        x2 = x0 - (f(x0) / (f(x1) - f(x0))) * (x1 - x0)
        x0 = x1  #para la nueva secante descarto solo el punto más viejo (x0) y me quedo con x1 y x2
        x1 = x2
    if abs(x1 - x0) >= tol:
        raise ValueError("Secante no converge en max_iter iteraciones")
    return x1


##BISECCION 
def my_bisection(f, a, b, tol=1e-10, max_iter=100):
    if f(a) * f(b) > 0:
        raise ValueError("f(a) y f(b) tienen el mismo signo: no hay raíz garantizada en [a, b]")
    x1, x2 = a, b
    n_iter = 0
    while abs(x1 - x2) >= tol and n_iter < max_iter:
        n_iter += 1
        xm = (x1 + x2) / 2
        if f(xm) * f(x2) >= 0:
            x2 = xm
        else:
            x1 = xm
    return (x1 + x2) / 2  # punto medio del intervalo final: error máximo tol/2
