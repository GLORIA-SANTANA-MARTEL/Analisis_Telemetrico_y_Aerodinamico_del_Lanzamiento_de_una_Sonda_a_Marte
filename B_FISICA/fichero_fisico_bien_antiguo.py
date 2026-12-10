import sys 
import os 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # Obtiene la ruta absoluta del archivo, sube un nivel: B_FISICA, sube otro nivel: carpeta raíz del proyecto, añade la ruta a la búsqueda de módulos 
 
import numpy as np 
from A_MATEMATICAS.fichero_matematico import my_LU, my_bisection, my_derivative, my_interpolante, my_regression_vandermonde, my_trapecio_acumulado 
 
 
#1.BALANCE DE MASAS DE PROPELENTE 
def calcular_masas(): 
    A = np.array([[1.0, 1.0, 1.0],[1.0, 1.0, -1.0],[1.0, -2.0, 0.0]]) 
    b = np.array([50000.0, 15000.0, 0.0]) 
 
##LU 
    resultado_lu = my_LU(A, b) 
    return resultado_lu 
 
 
#2.CALIBRACION DEL SENSOR DE PRESION DINAMICA 
def calibrar_sensor(V_sensor, P_sensor): 
    coeficientes = my_regression_vandermonde(V_sensor, P_sensor, 2) 
    return coeficientes 
 
 
#3.RECONSTRUCCION DE LA TRAYECTORIA (ALTITUD) 
def reconstruir_trayectoria_altitud(t_vuelo, v_vuelo): 
    altitudes = my_trapecio_acumulado(t_vuelo, v_vuelo) 
    return altitudes 


#4.ESTIMACION DE LA DENSIDAD ATMOSFERICA 
def estimar_densidad_atmosferica(t_vuelo, v_vuelo, altitudes_tab, densidades_tab): 
    altitudes = reconstruir_trayectoria_altitud(t_vuelo, v_vuelo) 
    densidades = my_interpolante(altitudes_tab, densidades_tab, altitudes) 
    return densidades 
 
 
#5.CALCULO DE ACELERACION ESTRUCTURAL 
def calcular_aceleracion_estructural(t_vuelo, v_vuelo): 
    #Hay que derivar la velocidad respecto al tiempo para obtener la aceleración. 
    aceleraciones = my_derivative(t_vuelo, v_vuelo) 
    return aceleraciones 
 
 
# 6. INSTANTE CRITICO DEL VUELO (MACH TARGET) 
def calcular_instante_critico(v_target=340.0): 
    def f(t): 
        v_actual = 2500 * (1 / (1 + np.exp(-0.05 * (t - 60)))) - 118 
        return v_actual - v_target 
    t_critico = my_bisection(f, 0.0, 120.0) 
    return t_critico


#0.DATOS DE PARTIDA Y EJECUCION (solo existen dentro de main, no son globales) 
def main(): 
    # 1. Datos para calibracion del tubo Pitot (Voltaje [V] vs Presion [kPa]) 
    V_sensor = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8]) 
    P_sensor = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3]) 
    # 2. Modelo atmosferico terrestre simplificado (Altitud [m] vs Densidad [kg/m^3]) 
    altitudes_tab = np.array([0, 5000, 10000, 15000, 20000, 25000, 30000]) 
    densidades_tab = np.array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018]) 
    # 3. Telemetria de vuelo: Tiempo [s] (muestreo a 1 Hz durante 2 min) 
    t_vuelo = np.linspace(0, 120, 121) 
    # Perfil de velocidad simulado [m/s] (modelo logistico)
    v_vuelo = 2500 * (1 / (1 + np.exp(-0.05 * (t_vuelo - 60)))) - 118 
 
    print("1. Masas [kg]:", calcular_masas()) 
    print("2. Coeficientes del sensor:", calibrar_sensor(V_sensor, 
P_sensor)) 
    print("3. Altitud final [m]:", 
reconstruir_trayectoria_altitud(t_vuelo, v_vuelo)[-1]) 
    print("4. Densidad final [kg/m^3]:", 
estimar_densidad_atmosferica(t_vuelo, v_vuelo, altitudes_tab, 
densidades_tab)[-1]) 
    print("5. Aceleración inicial [m/s^2]:", 
calcular_aceleracion_estructural(t_vuelo, v_vuelo)[0]) 
    print("6. Instante crítico [s]:", calcular_instante_critico()) 
 
 
if __name__ == "__main__": 
    main() 