import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # Obtiene la ruta absoluta del archivo, sube un nivel: B_FISICA, sube otro nivel: carpeta raíz del proyecto, añade la ruta a la búsqueda de módulos

import numpy as np
from A_MATEMATICAS.fichero_matematico import my_LU, my_bisection, my_derivative, my_interpolante, my_regression_vandermonde, my_trapecio_acumulado


#0.DATOS DE PARTIDA (dentro de una función: así no son variables globales y cualquier fichero los pide con una llamada)
def datos_de_partida():
    # 1. Datos para calibracion del tubo Pitot (Voltaje [V] vs Presion [kPa])
    V_sensor = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8])
    P_sensor = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3])

    # 2. Modelo atmosferico terrestre simplificado (Altitud [m] vs Densidad [kg/m^3])
    altitudes_tab = np.array([0, 5000, 10000, 15000, 20000, 25000, 30000])
    densidades_tab = np.array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018])

    # 3. Telemetria de vuelo: Tiempo [s] (muestreo a 1 Hz durante 2 min)
    t_vuelo = np.linspace(0, 120, 121)

    # Perfil de velocidad simulado [m/s] (modelo logistico)
    v_vuelo = perfil_velocidad(t_vuelo)

    return {"V_sensor": V_sensor, "P_sensor": P_sensor,
            "altitudes_tab": altitudes_tab, "densidades_tab": densidades_tab,
            "t_vuelo": t_vuelo, "v_vuelo": v_vuelo}

def perfil_velocidad(t):
    # v(t) = 2500 * logistica - 118 [m/s]. Se usa para v_vuelo y para la funcion residual del apartado 6 (así la formula no se escribe dos veces)
    return 2500 * (1 / (1 + np.exp(-0.05 * (t - 60)))) - 118


#1.BALANCE DE MASAS DE PROPELENTE
def calcular_masas():
    A = np.array([[1.0, 1.0, 1.0],[1.0, 1.0, -1.0],[1.0, -2.0, 0.0]])
    b = np.array([50000.0, 15000.0, 0.0])
##LU
    resultado_lu = my_LU(A, b)  # [kg] m1, m2, m3. Alternativa con el modulo de algebra lineal de numpy: np.linalg.solve(A, b)
    return resultado_lu

#2.CALIBRACION DEL SENSOR DE PRESION DINAMICA
def calibrar_sensor(V_sensor, P_sensor):
    coeficientes = my_regression_vandermonde(V_sensor, P_sensor, 2)  # [ordenada theta0 (kPa), pendiente theta1 (kPa/V)]
    return coeficientes

#3.RECONSTRUCCION DE LA TRAYECTORIA (ALTITUD)
def reconstruir_trayectoria_altitud(t_vuelo, v_vuelo):
    altitudes = my_trapecio_acumulado(t_vuelo, v_vuelo)  # [m] orden de magnitud: ~1.4e5 m (~136 km) tras 2 min, coherente con un lanzador pesado
    return altitudes

#4.ESTIMACION DE LA DENSIDAD ATMOSFERICA
def estimar_densidad_atmosferica(altitudes, altitudes_tab, densidades_tab):
    # Recibe las altitudes ya calculadas en el apartado 3 (no las recalcula)
    # Por encima de 30 km la tabla se acaba: my_interpolante mantiene el ultimo valor (0.018 kg/m^3) en vez de extrapolar, pq extrapolando salia densidad negativa
    densidades = my_interpolante(altitudes_tab, densidades_tab, altitudes)
    return densidades

#5.CALCULO DE ACELERACION ESTRUCTURAL
def calcular_aceleracion_estructural(t_vuelo, v_vuelo):
    #Hay que derivar la velocidad respecto al tiempo para obtener la aceleración.
    aceleraciones = my_derivative(t_vuelo, v_vuelo)  # [m/s^2] pico teorico = 2500*0.05/4 = 31.25 m/s^2 (~3.2 g), orden de magnitud razonable
    return aceleraciones

# 6. INSTANTE CRITICO DEL VUELO (MACH TARGET)
def calcular_instante_critico(v_target=340.0, t_min=0.0, t_max=120.0):
    def f(t):
        return perfil_velocidad(t) - v_target
    # Intervalo inicial [0, 120] s: v(t) es creciente, v(0) ~ 0.56 m/s y v(120) ~ 2264 m/s, asi que para v_target entre 300 y 1000 m/s f cambia de signo
    # y la biseccion converge siempre (Newton necesita derivada y puede divergir)
    if f(t_min) * f(t_max) > 0:
        raise ValueError("v_target fuera del rango de velocidades alcanzado en el intervalo")
    t_critico = my_bisection(f, t_min, t_max)  # [s]
    return t_critico


def main():
    datos = datos_de_partida()
    t_vuelo, v_vuelo = datos["t_vuelo"], datos["v_vuelo"]
    altitudes = reconstruir_trayectoria_altitud(t_vuelo, v_vuelo)
    ordenada, pendiente = calibrar_sensor(datos["V_sensor"], datos["P_sensor"])

    print("1. Masas [kg]:", calcular_masas())
    print(f"2. Calibracion: ordenada = {ordenada:.4f} kPa, pendiente = {pendiente:.4f} kPa/V")
    print("3. Altitud final [m]:", altitudes[-1])
    print("4. Densidad final [kg/m^3]:", estimar_densidad_atmosferica(altitudes, datos["altitudes_tab"], datos["densidades_tab"])[-1])
    print("5. Aceleración inicial [m/s^2]:", calcular_aceleracion_estructural(t_vuelo, v_vuelo)[0])
    print("6. Instante crítico [s]:", calcular_instante_critico(340.0))

if __name__ == "__main__":
    main()