import matplotlib.pyplot as plt
from numpy import array
import numpy as np


# 1. GRÁFICA DE MASAS

def grafica_masas(ax, gauss, lu, color="green"):

    # Limpiar el eje antes de representar los nuevos datos
    ax.clear()

    # Nombres de los tres tanques de propelente
    tanques = ["Tanque 1", "Tanque 2", "Tanque 3"]

    # Representar las masas obtenidas mediante Gauss y LU
    ax.bar(tanques, gauss, color=color, label="Gauss") ##bar de barras
    ax.plot(tanques, lu, "x--", color="black", label="LU")

    # Configurar tamaño, título y nombres de los ejes
    ax.set_title("Balance de Masas de Propelente", fontsize=20)
    ax.set_xlabel("Tanques de propelente", fontsize=20)
    ax.set_ylabel("Masa [kg]", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    # Establecer los límites del eje vertical
    ax.set_ylim(0, 26000)

    # Añadir cuadrícula y leyenda
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=20)

       
# 2. GRÁFICA DE CALIBRACIÓN DEL SENSOR

def grafica_sensor(ax, voltaje, presion, coeficientes, color="green"):
    # Limpiar el eje
    ax.clear()

    # Convertir las listas en arrays de NumPy
    voltaje = array(voltaje)
    presion = array(presion)

    # Representar los datos experimentales
    ax.plot(voltaje, presion, "o", label="Datos sensor")

    # Representar la recta de calibración
    if coeficientes is not None:
        ajuste = coeficientes[0] + coeficientes[1] * voltaje
        ax.plot(voltaje, ajuste, "-", color=color, label="Recta de calibración")

    # Configurar título y ejes
    ax.set_title("Calibración del Sensor de Presión Dinámica", fontsize=20)
    ax.set_xlabel("Voltaje del sensor [V]", fontsize=20)
    ax.set_ylabel("Presión dinámica [kPa]", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    # Añadir cuadrícula y leyenda
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=20)


# 3. GRÁFICA DE ALTITUD

def grafica_altitud(ax, tiempo, altitud, color="green"):

    # Limpiar el eje antes de representar los nuevos datos
    ax.clear()

    # Representar la evolución de la altitud respecto al tiempo
    ax.plot(tiempo, altitud, color=color, label="Altitud")

    # Configurar título y nombres de los ejes
    ax.set_title("Reconstrucción de la Trayectoria: Altitud", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=20)
    ax.set_ylabel("Altitud [m]", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    # Añadir cuadrícula y leyenda
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=20)


# 4. GRÁFICA DE DENSIDAD

def grafica_densidad(ax, tiempo, densidad, color="green"):

    # Limpiar el eje antes de representar los nuevos datos
    ax.clear()

    # Representar la variación de la densidad con la altitud
    ax.plot(tiempo, densidad, color=color, label="Densidad")
    # Configurar título y nombres de los ejes
    ax.set_title("Evolución de la Densidad Atmosférica", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=20)
    ax.set_ylabel("Densidad [kg/m³]", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    # Añadir cuadrícula y leyenda
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=20)

  
# 5. GRÁFICA DE ACELERACIÓN

def grafica_aceleracion(ax, tiempo, aceleracion, color="green"):

    # Limpiar el eje antes de representar los nuevos datos
    ax.clear()

    # Representar la evolución de la aceleración respecto al tiempo
    ax.plot(tiempo, aceleracion, color=color, label="Aceleración")

    # Configurar título y nombres de los ejes
    ax.set_title("Evolución de la Aceleración", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=20)
    ax.set_ylabel("Aceleración [m/s²]", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    # Añadir cuadrícula y leyenda
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=20)



# 6. GRÁFICA DE MACH 1

def grafica_mach1(ax, tiempo, velocidad, t_crit, v_target, color="green"):

    # Limpiar el eje antes de representar los nuevos datos
    ax.clear()

    # Representar la evolución de la velocidad respecto al tiempo
    ax.plot(tiempo, velocidad, color=color, label="Velocidad v(t)")

    # Añadir la línea horizontal de velocidad diana (por defecto Mach 1) y el punto crítico
    ax.axhline(y=v_target, linestyle="--", label="Velocidad diana (v_target)")
    ax.plot(t_crit, v_target, "o", label= "Instante crítico (t_crit)")

    # Configurar título y nombres de los ejes
    ax.set_title("Instante Crítico del Vuelo (Mach 1 / Velocidad Diana)", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=20)
    ax.set_ylabel("Velocidad [m/s]", fontsize=20)
    ax.tick_params(axis="both", labelsize=20)

    # Añadir cuadrícula y leyenda
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=20)




# ============================================================
# EJECUCIÓN DE LAS GRÁFICAS
# ============================================================

if __name__ == "__main__":

    # Crear una figura con seis espacios para representar las gráficas
    fig, axs = plt.subplots(3, 2, figsize=(13, 12))

    # --------------------------------------------------------
    # Introducir los datos correspondientes a cada gráfica
    # --------------------------------------------------------

    # Datos para la gráfica de masas (3 tanques)
    gauss = [0, 0, 0]
    lu = [0, 0, 0]

    # Datos para la gráfica del sensor
    voltaje = [0, 0, 0]
    presion = [0, 0, 0]
    coeficientes = [0, 0]

    # Datos para las gráficas de trayectoria y vuelo
    tiempo = [0, 0, 0]
    altitud = [0, 0, 0]
    densidad = [0, 0, 0]
    aceleracion = [0, 0, 0]
    velocidad = [0, 0, 0]

    # --------------------------------------------------------
    # Llamar a las funciones y asignar cada gráfica a su eje
    # --------------------------------------------------------

    grafica_masas(axs[0, 0], gauss, lu)
    grafica_sensor(axs[0, 1], voltaje, presion, coeficientes)

    grafica_altitud(axs[1, 0], tiempo, altitud)
    grafica_densidad(axs[1, 1], tiempo, densidad)

    grafica_aceleracion(axs[2, 0], tiempo, aceleracion)
    grafica_mach1(axs[2, 1], tiempo, velocidad, t_crit=0, v_target=340)

    # Ajustar automáticamente los espacios entre gráficas
    fig.tight_layout(pad=3.0)

    # Mostrar todas las gráficas en pantalla
    plt.show()