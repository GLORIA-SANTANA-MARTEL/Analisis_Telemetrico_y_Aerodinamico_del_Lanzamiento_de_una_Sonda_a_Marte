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

    candidatos = np.abs(U[k:, k])        # solo las filas k..N-1 de la columna k
    fila_relativa = np.argmax(candidatos)  # posición dentro del trozo [k:]
    if candidatos[fila_relativa] < tol:
        raise ValueError(f"Matriz singular: sin pivote válido en columna {k}")
    return k + fila_relativa             # índice en la matriz completa

### Gauss

def my_Gauss(A, b, tol_pivote=1e-15, tol_cond=1e12):
    # Resuelve A·x = b por eliminación gaussiana con pivoteo parcial.

    # No modifica A ni b. Lanza ValueError si A es singular.
    
    U = np.array(A, dtype=float)  # copias en float: no tocan A ni b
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
    # Resuelve A·x = b por factorización LU propia (misma firma que antes)
    L, U, orden = my_LU_factorizar(A, tol_pivote, tol_cond)
    return my_LU_resolver(L, U, orden, b)

def my_LU_factorizar(A, tol_pivote=1e-15, tol_cond=1e12):
    # Factoriza A en P·A = L·U con pivoteo parcial, sin modificar A.
    # Devuelve L (triangular inferior con unos en la diagonal), U (triangular superior) y orden, vector de enteros tal que A[orden] == L @ U.
    # Supone A cuadrada. Si es singular lanza ValueError.

    U = np.array(A, dtype=float)  # copia en float: no toca A y evita el casting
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
        # Fila_i <- Fila_i - multiplicador_i * Fila_k, para todas las filas a la vez
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])
        U[k + 1:, k] = 0.0  # por construcción valen 0; evita restos de ~1e-17

    return L, U, orden

def my_LU_resolver(L, U, orden, b):
    # Resuelve A·x = b con la factorización P·A = L·U de my_LU_factorizar.
    # Dos pasos: L·y = b[orden] (hacia delante) y U·x = y (hacia atrás).
    # No modifica b. x sale en las unidades de la incógnita del sistema.

    N = len(b)
    b_ordenado = np.array(b, dtype=float)[orden]  # indexar con un array copia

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

    D = np.diag(A)                      # vector con la diagonal
    if np.any(np.abs(D) < 1e-15):
        raise ValueError("Cero en la diagonal: Jacobi no es aplicable")
    R = A - np.diagflat(D)              # A con la diagonal puesta a 0
    
    x = np.zeros(len(b))                # suposición inicial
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

# 3.INTEGRACION NUMERICA 1: TODAS SON GENERALES, VALEN SI NO SON EQUISPACIADOS (la variable respecto a la cual integro) LOS INTERVALOS (NO LOS SACO F.COMUN)

## Sumas de Riemann (grado q=0, constantes): descartada por error O(dx), pero al ser v(t) monótona acota el área real por tramos (creciente, decreciente)
def my_sumas_riemann(x, y):
    dx = x[1:] - x[:-1]  # Ancho de cada base: general (vale si no es equiespaciada)
    I_izquierda = np.sum(y[:-1] * dx)  # Suma por la izquierda (no "inferior", ya que depende de si crece o decrece)
    I_derecha = np.sum(y[1:] * dx) # Suma por la derecha
    return I_izquierda, I_derecha # Acotan la integral real entre ambas, su media seria la regla del trapecio


##Regla del Trapecio (grado q=1, rectas) error de orden O(dx^2) 

###Trapecio compuesto (devuelve un escalar, no sirve, necesito conocer los valores que va tomando para poder hacer la grafica...)
def my_trapecio_compuesto(x, y):
    dx = x[1:] - x[:-1]  # Ancho de cada base
    I_trapecio = np.sum ( (y[1:] + y[:-1]) * dx / 2 )
    return I_trapecio

###Trapecio acumulado (devuelve un array de 121 numeros en nuestro caso, necesito saber la altitud en un tiempo concreto para poder calcular la densidad del p4)
def my_trapecio_acumulado(x, y):
    dx = x[1:] - x[:-1]  # Ancho de cada base (120 elementos)
    areas = (y[1:] + y[:-1]) * dx / 2  # Área individual de cada trapecio (120 elementos), asi vemos como va avanzando para graficar
    I_trapecio_acumulado = np.zeros (len(x)) # Vector de 121 ceros (el primero en t=0 ya vale 0)
    I_trapecio_acumulado[1:] = np.cumsum(areas)  #Rellenamos desde t_1 hasta t_N con la suma acumulada, ESTO HACE CUMSUM [A1,  A1 + A2,  A1 + A2 + A3,  ...,  suma_total], el cero en t=0 lo pongo yo en la linea anterior, no cumsum ( no puede caluclar la integral de 0 a 0 pq no tiene sentido al no existir dx)
    return I_trapecio_acumulado


##Regla de Simpson (grado q=2, parábolas) numero intervalos par => numero nodos impar, 120 intervalos si es par pero no sirve para dar la trayectoria en segundos impares y la necesito para graficar, si el número de nodos fuera par, quedarían subintervalos impares y tendrías que resolver el último subintervalo suelto con la regla del trapecio
def my_simpson(x,y):
    numero_subintervalos = len(x) - 1 #uno menos q el numero de nodos
    if numero_subintervalos % 2 != 0: #no es par
        raise ValueError("Número impar de intervalos, no se puede aplicar la regla de Simpson") #esto interrumpe la ejecución y lanza error explicito en la entrada, a diferencia del none q no cortaria el programa ahora sino q crearia errores al llamar a la funcion mas adelante
    else:
        dx = x[1:] - x[:-1] #120 anchos
        subint1 = dx[0::2] #ancho, salta 1 punto entre medias de 2 puntos        
        subint2 = dx[1::2] #ancho, recorre los índices impares que saltó subint1  #60 parabolas pq tenemos 120 intervalos
        y_izq = y[0:-2:2]  #60 alturas iniciales de cada parábola (y0, y2, ..., y118)
        y_med = y[1:-1:2]  #60 alturas centrales de cada parábola (y1, y3, ..., y119)
        y_der = y[2::2]    #60 alturas finales de cada parábola (y2, y4, ..., y120)

        areas_parabolas = ((subint1 + subint2) / 6) * ((2 - subint2 / subint1) * y_izq + ((subint1 + subint2) ** 2 / (subint1 * subint2)) * y_med + (2 - subint1 / subint2) * y_der) #Área bajo cada parábola (el 6 sale de integrar un polinomio de grado 2)
        I_simpson = np.sum(areas_parabolas) # Sumamos las 60 áreas (una por cada pareja de intervalos) para obtener la integral total
        return I_simpson


# 4.INTERPOLACION 1D

def my_clip(x, minimo, maximo):
    # Caso 1: si x es un número suelto
    if np.ndim(x) == 0:
        if x < minimo:
            return minimo
        elif x > maximo:
            return maximo
        return x

    # Caso 2: si x es un vector, recorremos elemento a elemento
    resultado = np.array(x)
    for k in range(len(x)):
        if resultado[k] < minimo:
            resultado[k] = minimo
        elif resultado[k] > maximo:
            resultado[k] = maximo
    return resultado


def my_searchsorted(x_datos, x):
    # Caso 1: si x es un número suelto, contamos cuántos datos son menores
    if np.ndim(x) == 0:
        contador = 0
        for dato in x_datos:
            if dato < x:
                contador += 1
        return contador

    # Caso 2: si x es un vector, hacemos lo mismo para cada elemento
    indices = np.zeros(len(x), dtype=int)
    for k in range(len(x)):
        contador = 0
        for dato in x_datos:
            if dato < x[k]:
                contador += 1
        indices[k] = contador
    return indices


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

# 5.DERIVACION NUMERICA 1D
def my_derivative(x, y):  # x:vector tiempo ; y:vector velocidad PARA EL APARTADO 5 SI, LUEGO NO
    dydx = np.zeros(len(x))  #Vector de ceros con la misma longitud que x
    dydx[0] = (y[1] - y[0]) / (x[1] - x[0])  #Contorno inicial: diferencia finita adelantada
    dydx[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])  #Puntos interiores: diferencia finita centrada
    dydx[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2]) #Contorno final: diferencia finita atrasada
    return dydx


# 6.ECUACION NO LINEAL  busco las raices                                                 
##NEWTON
def my_newton(f, dfdx, x0):
    tolerance = 1e-10
    n_iterations = 0
    x1 = x0
    dx = 1.0  #mayor q tol para poder entrar al while la 1vez (luego se sustituye)
    while abs(dx) >= tolerance and n_iterations < 100:
        n_iterations += 1
        dx = -f(x1) / dfdx(x1) #despeja el dx de la ec de la recta tg
        x2 = x1 + dx #lo q me desplazo para el nuevo punto
        x1 = x2 #para actualizar el punto donde calculara la nueva tg
    return x1

##SECANTE 
def my_secante(f, x0, x1):
    tolerance = 1e-10
    n_iterations = 0
    while abs (x1-x0) >= tolerance and n_iterations < 100:
        n_iterations += 1
        x2 = x0 - (f(x0) / (f(x1) - f(x0))) * (x1-x0)
        x0 = x1 #para la nueva secante descarto solo el punto más viejo (x0) y me quedo con x1 y x2
        x1 = x2 #ojo se pone aqui y no antes pq sino perderia el dato de x1
    return x1   


##BISECCION 
def my_bisection(f, a, b):
    x1, x2 = a, b
    n_iterations = 0 #empezamos en 0
    tolerance = 1e-10
    while abs (x1-x2) >= tolerance and n_iterations < 100:  #si pongo or y ya ha encontrado la raiz seguiria buscando
        n_iterations += 1
        xm = (x1+x2) / 2
        if f(xm)*f(x2) >= 0:
            x2 = xm
        else: #si es negativo contiene la raiz si o si
            x1 = xm
    return xm  #se puede poner xm, x1 o x2 pq es representan ahora la misma raiz

