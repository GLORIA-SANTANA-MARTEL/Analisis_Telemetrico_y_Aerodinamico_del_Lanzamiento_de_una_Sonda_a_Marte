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


## TEST BALANCE DE MASAS DE PROPELENTE
def Test_balance_masas():
<<<<<<< HEAD
    datos = datos_de_partida()
    A = datos["A_masas"]
    b = datos["b_masas"]
    m1, m2, m3 = calcular_masas(A, b)
=======
    datos = datos_de_partida ()
    m1, m2, m3 = calcular_masas(datos["A_masas"], datos["b_masas"])
>>>>>>> f3897cdbbdc14b23cb7d04a1506657a69084418f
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
    referencia = np.gradient(v_vuelo, t_vuelo)

    if norm(aceleracion[1:-1] - referencia[1:-1]) < 1e-10:
        print("Test Aceleracion: CORRECTO")
    else:
        print("Test Aceleracion: ERROR")


## TEST INSTANTE CRITICO
def Test_instante_critico():
    tcrit = calcular_instante_critico()
    velocidad = perfil_velocidad(tcrit)

    if abs(velocidad - 340) < 1e-8:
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