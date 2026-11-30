# MÉTODOS DE SOLUCIÓN DE SISTEMAS DE ECUACIONES LINEALES

from scipy.linalg import lu_factor, lu_solve
from numpy import dot, array, zeros, matmul, transpose
from numpy.linalg import norm
import numpy as np
from numpy.linalg import cond, solve

# 1. RESOLUCION DE SISTEMAS LINEALES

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
  print("x =", x, matmul(A,x)-b )
  return x

## Iterativos

### Jacobi

def my_Jacobi(A,b): 

    N = len(b)
    x, D, R = zeros(N), zeros(N), zeros((N,N))
    xn = 1 + x 
    tolerance = 1e-10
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



# 2. REGRESION LINEAL

## Vandermonde
def Vandermonde(x, N, M): 
   
    return array( [  [ x[j]**i for i in range(N) ] for j in range(M) ] ) 

## Regression Vandermonde
def regression_vandermonde(x, y, N): 

      M = len(x)
      A = Vandermonde(x, N, M) 
     
      return solve( matmul(transpose(A), A ), matmul(transpose(A), y) ) 

## Polynomial
def polynomial(w, x): 

   N = len(w)
   return sum(   w[k] * x**k for k in range(N) )



# 3. INTERPOLACION 1D



# 4. DERIVACIÓN NUMERICA 1D

## Derivada según su definición

def my_derivative(f, x0):
    h = 1e-5
    return (f(x0+h) - f(x0-h)) / (2*h)



# 5. INTEGRACIÓN NUMERICA 1D

  ##Sumas Riemann (grado q=0, constantes) esta no la usamos pq es poco exacta

  ##Regla del Trapecio (grado q=1, rectas) usamos esta pq tenemos 121 nodos (120 trapecios)
    ###Trapecio compuesto (devuelve un escalar, no sirve, necesito conocer los valores que va tomando para poder hacer la grafica...)

    ###Trapecio acumulado (devuelve un array de 121 numeros en nuestro caso, necesito saber la altitud en un tiempo concreto para poder calcular la densidad del p4)

  ##Regla de Simpson (grado q=2, parábolas)


# 6. ECUACION NO LINEAL

## Ceros de Funciones

### Newton
def my_Newton(f, dfdx, x0):
    tolerance = 1e-15
    dx = 1
    i = 0

    while abs(dx) >= tolerance:
        dx = - f(x0) / dfdx(x0)
        x1 = x0 + dx
        i = i + 1
        print("Iteración", i, ": dx =", format(dx, "e"))
        x0 = x1
    return x0

# *EJEMPLO DE FUNCIÓN*
# def f(x):
#     return x**3 - x - 2
# def dfdx(x):
#     return 3*x**2 - 1
# x0 = 1
# print("Solución:", my_Newton(f, dfdx, x0))



### Secante


### Bisección
