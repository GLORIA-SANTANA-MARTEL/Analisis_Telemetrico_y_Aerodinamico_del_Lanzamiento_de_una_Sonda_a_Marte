import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Añade la ruta raíz del proyecto a la búsqueda de módulos

import numpy as np

from A_MATEMATICAS.fichero_matematico import (
    my_LU,
    my_bisection,
    my_derivative,
    my_interpolante,
    my_regression_vandermonde,
    my_trapecio_acumulado
)


# 0. DATOS DE PARTIDA

def datos_de_partida():

    # 1. Datos para calibración del tubo Pitot (Voltaje [V] vs Presión [kPa])
    V_sensor = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8])
    P_sensor = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3])

    # 2. Modelo atmosférico simplificado (Altitud [m] vs Densidad [kg/m^3])
    altitudes_tab = np.array([0, 5000, 10000, 15000, 20000, 25000, 30000])
    densidades_tab = np.array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018])

    # 3. Telemetría de vuelo: Tiempo [s] (muestreo a 1 Hz durante 2 min)
    t_vuelo = np.linspace(0, 120, 121)
    v_vuelo = perfil_velocidad(t_vuelo)

    # 4. Sistema de ecuaciones para el balance de masas
    A_masas = np.array([
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -2.0, 0.0]
    ])

    b_masas = np.array([50000.0, 15000.0, 0.0])

    return {
        "V_sensor": V_sensor,
        "P_sensor": P_sensor,
        "altitudes_tab": altitudes_tab,
        "densidades_tab": densidades_tab,
        "t_vuelo": t_vuelo,
        "v_vuelo": v_vuelo,
        "A_masas": A_masas,
        "b_masas": b_masas
    }


def perfil_velocidad(t):
    # v(t) = 2500 * logística - 118 [m/s]
    return 2500 * (1 / (1 + np.exp(-0.05 * (t - 60)))) - 118


# 1. BALANCE DE MASAS DE PROPELENTE

def calcular_masas(A, b):
    resultado_lu = my_LU(A, b)  # [kg] m1, m2, m3
    return resultado_lu


# 2. CALIBRACIÓN DEL SENSOR DE PRESIÓN DINÁMICA

def calibrar_sensor(V_sensor, P_sensor):
    coeficientes = my_regression_vandermonde(V_sensor, P_sensor, 2)
    return coeficientes


# 3. RECONSTRUCCIÓN DE LA TRAYECTORIA (ALTITUD)

def reconstruir_trayectoria_altitud(t_vuelo, v_vuelo):
    altitudes = my_trapecio_acumulado(t_vuelo, v_vuelo)
    return altitudes


# 4. ESTIMACIÓN DE LA DENSIDAD ATMOSFÉRICA

def estimar_densidad_atmosferica(altitudes, altitudes_tab, densidades_tab):
    # Por encima de 30 km se mantiene el último valor de la tabla
    densidades = my_interpolante(altitudes_tab, densidades_tab, altitudes)
    return densidades


# 5. CÁLCULO DE ACELERACIÓN ESTRUCTURAL

def calcular_aceleracion_estructural(t_vuelo, v_vuelo):
    aceleraciones = my_derivative(t_vuelo, v_vuelo)
    return aceleraciones


# 6. INSTANTE CRÍTICO DEL VUELO (MACH TARGET)

def calcular_instante_critico(v_target=340.0, t_min=0.0, t_max=120.0):

    def f(t):
        return perfil_velocidad(t) - v_target

    # Se comprueba que la función cambia de signo en el intervalo
    if f(t_min) * f(t_max) > 0:
        raise ValueError("v_target fuera del rango de velocidades alcanzado en el intervalo")

    t_critico = my_bisection(f, t_min, t_max)
    return t_critico


def main():

    datos = datos_de_partida()

    t_vuelo = datos["t_vuelo"]
    v_vuelo = datos["v_vuelo"]

    altitudes = reconstruir_trayectoria_altitud(t_vuelo, v_vuelo)
    ordenada, pendiente = calibrar_sensor(datos["V_sensor"], datos["P_sensor"])

    print("1. Masas [kg]:", calcular_masas(datos["A_masas"], datos["b_masas"]))
    print(f"2. Calibración: ordenada = {ordenada:.4f} kPa, pendiente = {pendiente:.4f} kPa/V")
    print("3. Altitud final [m]:", altitudes[-1])
    print("4. Densidad final [kg/m^3]:", estimar_densidad_atmosferica(altitudes, datos["altitudes_tab"], datos["densidades_tab"])[-1])
    print("5. Aceleración inicial [m/s^2]:", calcular_aceleracion_estructural(t_vuelo, v_vuelo)[0])
    print("6. Instante crítico [s]:", calcular_instante_critico(340.0))


if __name__ == "__main__":
    main()
