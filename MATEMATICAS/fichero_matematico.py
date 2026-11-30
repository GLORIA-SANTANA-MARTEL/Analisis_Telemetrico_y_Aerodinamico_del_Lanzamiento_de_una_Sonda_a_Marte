# MÉTODOS DE SOLUCIÓN DE SISTEMAS DE ECUACIONES LINEALES

### Librerías de importación
from scipy.linalg import lu_factor, lu_solve
from numpy import dot, array, zeros, matmul, transpose
from numpy.linalg import norm
import numpy as np
from numpy.linalg import cond, solve

#1.RESOLUCION DE SISTEMAS LINEALES

## Directos

### Gauss

def  my_Gauss(A,b):

   N = len(b);  x = zeros(N)   
   for i in range(0, N): 
     pivoting_row_swapping( A, b, i, N)

     for k in range(i+1, N):  
       c = A[k,i] / A[i,i]  
       A[k,:] = A[k,:] - c * A[i,:] 
       b[k] = b[k] - c * b[i] 
     
   for i in range(N-1, -1, -1):
     x[i] = ( b[i] - dot( A[i,i+1:N], x[i+1:N] ) )/ A[i,i]

   return x 

#### Función de definición del pivote

def pivoting_row_swapping(A,b,k,N): 

     s = zeros(N)

     for i in range(k, N):   
       s[i] = max( abs(A[i,k:N]) ) 
      
     pivot = abs( A[k,k] / s[k] )
     l = k
     for j in range(k, N): 
       if abs( A[j,k] / s[j] ) > pivot: 
          pivot = abs( A[j,k] / s[j] )
          l = j

     if pivot == 0.0 :  print(" The matrix is singular "); exit()
       
     if l != k : 
        A[ [k, l] ,k:N] =  A[ [l, k], k:N]  
        ( b[k], b[l] ) =  ( b[l], b[k] )



### LU

def my_LU(A,b): 
  
  LU, piv = lu_factor(A)
  print("LU=", LU)
  print("pivot=", piv)

  x = lu_solve((LU, piv), b)
  print("x =", x, matmul(A,x)-b)
  return x





## Iterativos

### Jacobi

def my_Jacobi(A,b): 

    N = len(b)
    x, D, R = zeros(N), zeros(N), zeros((N,N))
    xn = 1 + x 
    tolerance = 1e-15
    k, max_iter = 0, 100

  #### Jacobi iteration
    for i in range(N): 
     for  j in range(N): 
       if i==j: 
          D[i] = A[i,j]
          R[i,j] = 0 
       else:
          R[i,j] = A[i,j]
   
    while norm(xn - x) > tolerance  and  k < max_iter: 
        x = xn
        xn = (b - dot(R, x)) / D
        k += 1

    return x 


### Gauss Seidel

def my_GaussSeidel(A,b):

    N = len(b)
    x1, x2, b1 = zeros(N), zeros(N), zeros(N)
    Error, tolerance = 1, 1e-10 
    k, max_iter = 0, 100

  #### Gauss Seidel iteration
    while Error > tolerance  and  k < max_iter: 

        x1[:] = x2[:]   # x1=x2 does not work 
        for i in range(N):
            b1[i] = b[i] - dot( A[i, i+1:], x1[i+1:] )  # old values  

        for i in range(N):
            x2[i]  = ( b1[i] - dot( A[i, :i], x2[:i] ) )/ A[i, i] 
         
        Error = norm(x2-x1)
        k += 1

    return x2  



# 2.REGRESION LINEAL

## Vandermonde
def my_Vandermonde(x, N, M): 
   
    return array( [  [ x[j]**i for i in range(N) ] for j in range(M) ] ) 

## Regression Vandermonde
def regression_vandermonde(x, y, N): 

      M = len(x)
      A = my_Vandermonde(x, N, M) 
     
      return solve( matmul(transpose(A), A ), matmul(transpose(A), y) ) 

## Polynomial
def my_polynomial(w, x): 

   N = len(w)
   return sum(   w[k] * x**k for k in range(N) )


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
#uso np.cumsum pq np.insert obliga a Python a crear una copia nueva del array y desplazar todos los elementos una posición a la derecha, tardaria mas

  ##Regla de Simpson (grado q=2, parábolas) numero intervalos par => numero nodos impar, 120 intervalos si es par pero no sirve para dar la trayectoria en segundos impares y la necesito para graficar, si el número de nodos fuera par, quedarían subintervalos impares y tendrías que resolver el último subintervalo suelto con la regla del trapecio
def my_simpson(x,y):
  numero_subintervalos = len(x) - 1 #uno menos q el numero de nodos
  if numero_subintervalos % 2 != 0: #no es par
     raise ValueError("Número impar de intervalos") #esto interrumpe la ejecución y lanza error explicito en la entrada, a diferencia del none q no cortaria el programa ahora sino q crearia errores al llamar a la funcion mas adelante
  else:
    dx = x[1:] - x[:-1] #120 anchos
    subint1 = dx[0::2] #ancho, salta 1 punto entre medias de 2 puntos
    subint2 = dx[1::2] #ancho, recorre los índices impares que saltó subint1
    #60 parabolas pq tenemos 120 intervalos
    y_izq = y[0:-2:2]  #60 alturas iniciales de cada parábola (y0, y2, ..., y118)
    y_med = y[1:-1:2]  #60 alturas centrales de cada parábola (y1, y3, ..., y119)
    y_der = y[2::2]    #60 alturas finales de cada parábola (y2, y4, ..., y120)

    areas_parabolas = ((subint1 + subint2) / 6) * ((2 - subint2 / subint1) * y_izq + ((subint1 + subint2) ** 2 / (subint1 * subint2)) * y_med + (2 - subint1 / subint2) * y_der) #Área bajo cada parábola (el 6 sale de integrar un polinomio de grado 2)
    I_simpson = np.sum(areas_parabolas) # Sumamos las 60 áreas (una por cada pareja de intervalos) para obtener la integral total
    return I_simpson


# 4.INTERPOLACION 1D conociendo el punto de antes y el de despues, cuanto valdria f de un punto en ese intervalo?
def my_interpolante(x_datos, y_datos, x): #x:vector altitudes NO TIEMPO OJO ; y:vector densidades
   y = np.zeros(len(x))




# 5.DERIVACION NUMERICA 1D
def my_derivative(x, y):  # x:vector tiempo ; y:vector velocidad PARA MI APARTADO 5 SI, LUEGO NO
  dydx = np.zeros(len(x))  #Vector de ceros con la misma longitud que x
  dydx[0] = (y[1] - y[0]) / (x[1] - x[0])  #Contorno inicial: diferencia finita adelantada
  dydx[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])  #Puntos interiores: diferencia finita centrada
  dydx[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2]) #Contorno final: diferencia finita atrasada
  return dydx


# 6.ECUACION NO LINEAL                                                         
  ##NEWTON
def my_newton():
   pass
  ##SECANTE 
def my_secante():
   pass 
  ##BISECCION 
def my_bisection():
   pass
