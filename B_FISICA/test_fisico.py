import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from numpy.linalg import norm
from B_FISICA.fichero_fisico import (
    datos_de_partida,
    calcular_masas,
    calibrar_sensor,
    reconstruir_trayectoria_altitud,
    estimar_densidad_atmosferica,
    calcular_aceleracion_estructural,
    calcular_instante_critico,
    perfil_velocidad
)
from A_MATEMATICAS.fichero_matematico import my_simpson

## TEST BALANCE DE MASAS DE PROPELENTE
def Test_balance_masas():
    datos = datos_de_partida()
    A = datos["A_masas"]
    b = datos["b_masas"]
    m1, m2, m3 = calcular_masas(A, b)
    if (
        abs(m1 + m2 + m3 - 50000) < 1e-8 and
        abs(m1 + m2 - m3 - 15000) < 1e-8 and
        abs(m1 - 2 * m2) < 1e-8
    ):
        print("Test Balance de Masas: CORRECTO")
    else:
        print("Test Balance de Masas: ERROR")


## TEST CALIBRACION DEL SENSOR DE PRESION DINAMICA
def Test_calibrar_sensor():
    datos = datos_de_partida()
    V_sensor, P_sensor = datos["V_sensor"], datos["P_sensor"]

    coeficientes = calibrar_sensor(V_sensor, P_sensor)
    # polyfit devuelve [pendiente, ordenada]; se invierte para igualar el orden de my_regression_vandermonde
    coeficientes_sol = np.polyfit(V_sensor, P_sensor, 1)[::-1]

    if norm(coeficientes - coeficientes_sol) < 1e-12:
        print("Test Calibracion Sensor: CORRECTO")
    else:
        print("Test Calibracion Sensor: ERROR")


## TEST ALTITUD
def Test_altitud():
    datos = datos_de_partida()
    t_vuelo, v_vuelo = datos["t_vuelo"], datos["v_vuelo"]

    altitud = reconstruir_trayectoria_altitud(t_vuelo, v_vuelo)

    dx = t_vuelo[1:] - t_vuelo[:-1]
    areas = (v_vuelo[1:] + v_vuelo[:-1]) * dx / 2
    referencia = np.zeros(len(t_vuelo))
    referencia[1:] = np.cumsum(areas)

    if norm(referencia - altitud) < 1e-10:
        print("Test Altitud: CORRECTO")
    else:
        print("Test Altitud: ERROR")


## TEST DENSIDAD
# np.interp también mantiene el valor del extremo fuera de la tabla, igual que my_interpolante
def Test_densidad_atmosferica():
    datos = datos_de_partida()
    altitud = reconstruir_trayectoria_altitud(datos["t_vuelo"], datos["v_vuelo"])
    densidad = estimar_densidad_atmosferica(altitud, datos["altitudes_tab"], datos["densidades_tab"])

    referencia = np.interp(altitud, datos["altitudes_tab"], datos["densidades_tab"])

    if norm(referencia - densidad) < 1e-10:
        print("Test Densidad: CORRECTO")
    else:
        print("Test Densidad: ERROR")


## TEST ACELERACION
def Test_aceleracion_estructural():
    datos = datos_de_partida()
    t_vuelo, v_vuelo = datos["t_vuelo"], datos["v_vuelo"]

    aceleracion = calcular_aceleracion_estructural(t_vuelo, v_vuelo)
    referencia = np.gradient(v_vuelo, t_vuelo, edge_order=2)

    if norm(aceleracion - referencia) < 1e-10:
        print("Test Aceleracion: CORRECTO")
    else:
        print("Test Aceleracion: ERROR")


## TEST INSTANTE CRITICO
# 1e-8 m/s: la bisección acota t a 1e-10 s, y con a ≈ 19 m/s² el error en v es de ~1e-9 m/s
def Test_instante_critico():
    tcrit = calcular_instante_critico()
    velocidad = perfil_velocidad(tcrit)

    if abs(velocidad - 340) < 1e-8:
        print("Test Instante Critico: CORRECTO")
    else:
        print("Test Instante Critico: ERROR")

## TEST ALTITUD CON SIMPSON
def Test_altitud_simpson():
    datos = datos_de_partida()
    altitud_final = reconstruir_trayectoria_altitud(datos["t_vuelo"], datos["v_vuelo"])[-1]
    if abs(my_simpson(datos["t_vuelo"], datos["v_vuelo"]) - altitud_final) < 1e-6:
        print("Test Altitud Simpson: CORRECTO")
    else:
        print("Test Altitud Simpson: ERROR")

## EJECUCION
if __name__ == "__main__":
    Test_balance_masas()
    Test_calibrar_sensor()
    Test_altitud()
    Test_densidad_atmosferica()
    Test_aceleracion_estructural()
    Test_instante_critico()
    Test_altitud_simpson()