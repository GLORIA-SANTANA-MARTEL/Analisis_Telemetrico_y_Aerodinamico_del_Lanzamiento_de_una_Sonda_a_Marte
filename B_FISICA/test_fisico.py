import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # Obtiene la ruta absoluta del archivo, sube un nivel: B_FISICA, sube otro nivel: carpeta raíz del proyecto, añade la ruta a la búsqueda de módulos

import numpy as np
from numpy.linalg import solve, norm
from A_MATEMATICAS.fichero_matematico import my_LU, my_bisection, my_derivative, my_interpolante, my_regression_vandermonde, my_trapecio_acumulado
from .fichero_fisico import (
    calcular_masas,
    calibrar_sensor,
    reconstruir_trayectoria_altitud,
    estimar_densidad_atmosferica,
    calcular_aceleracion_estructural,
    calcular_instante_critico,
    V_sensor,
    P_sensor,
    altitudes_tab,
    densidades_tab,
    t_vuelo,
    v_vuelo
)



## TEST BALANCE DE MASAS DE PROPELENTE

def Test_balance_masas():

    m1, m2, m3 = calcular_masas()

    if (
        abs(m1 + m2 + m3 - 50000) < 1e-12 and
        abs(m1 + m2 - m3 - 15000) < 1e-12 and
        abs(m1 - 2*m2) < 1e-10
       ):

        print("Test Balance de Masas: CORRECTO")

    else:

        print("Test Balance de Masas: ERROR")


## TEST CALIBRACION DEL SENSOR DE PRESION DINAMICA

def Test_calibrar_sensor():

    coeficientes = calibrar_sensor()
    coeficientes_sol = np.polyfit(V_sensor, P_sensor, 1)[::-1]
    #ployfit devuelve los resultados en orden inverso, por eso se hace [::-1] para invertir el orden y que coincida con la salida de my_regression_vandermonde

    if norm(coeficientes - coeficientes_sol) < 1e-3:
        print("Test Calibracion Sensor: CORRECTO")
    else:
        print("Test Calibracion Sensor: ERROR")



## TEST ALTITUD

def Test_altitud():

    altitud = reconstruir_trayectoria_altitud()

    dx = t_vuelo[1:] - t_vuelo[:-1]
    areas = (v_vuelo[1:] + v_vuelo[:-1])*dx/2

    referencia = np.zeros(len(t_vuelo))
    referencia[1:] = np.cumsum(areas)

    if norm(referencia-altitud) < 1e-10:
        print("Test Altitud: CORRECTO")
    else:
        print("Test Altitud: ERROR")



## TEST DENSIDAD

def Test_densidad_atmosferica():

    densidad = estimar_densidad_atmosferica()

    altitud = reconstruir_trayectoria_altitud()

    referencia = np.interp(
        altitud,
        altitudes_tab,
        densidades_tab
    )

    if norm(referencia-densidad) < 1e-10:
        print("Test Densidad: CORRECTO")
    else:
        print("Test Densidad: ERROR")



## TEST ACELERACION

def Test_aceleracion_estructural():

    aceleracion = calcular_aceleracion_estructural()

    referencia = np.gradient(v_vuelo,t_vuelo)

    if norm(aceleracion[1:-1]-referencia[1:-1]) < 1e-6:
        print("Test Aceleracion: CORRECTO")
    else:
        print("Test Aceleracion: ERROR")



## TEST INSTANTE CRITICO

def Test_instante_critico():

    tcrit = calcular_instante_critico()

    velocidad = 2500*(1/(1+np.exp(-0.05*(tcrit-60)))) - 118
    #verifica con el tiempo calculado que la velocidad es la deseada (Mach target)

    if abs(velocidad-340) < 1e-6:
        print("Test Instante Critico: CORRECTO")
    else:
        print("Test Instante Critico: ERROR")



## EJECUCION

if __name__ == "__main__":

    Test_balance_masas()
    Test_calibrar_sensor()
    Test_altitud()
    Test_densidad_atmosferica()
    Test_aceleracion_estructural()
    Test_instante_critico()
