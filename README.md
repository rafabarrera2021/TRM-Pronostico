# Pronóstico diario de la TRM

Herramienta que cada noche pronostica la TRM de la siguiente sesión del mercado cambiario colombiano
y publica el resultado en una página web. Corre sola en GitHub Actions; no necesitas tener tu
computador encendido.

**Qué pronostica.** La TRM que se calculará con las operaciones de la próxima sesión (7:30 a.m. a
1:00 p.m.) y que regirá desde el día siguiente. Entrega un valor central (modelo Ridge), el valor del
modelo de referencia AR(1) e intervalos del 80% y del 95%.

**Es una herramienta estadística personal, no una recomendación de compra o venta de divisas.**

---

## Instalación (una sola vez, ~10 minutos)

Los datos ya vienen inicializados en la carpeta `data/`, incluido el primer pronóstico registrado.

1. **Crea un repositorio en GitHub.** En github.com, botón **New repository**. Nombre sugerido:
   `trm-pronostico`. Márcalo como **Public**: GitHub Pages es gratuito solo para repositorios públicos.
   Todos los datos son públicos (Banco de la República, Banco Central de Brasil, Yahoo Finance).
2. **Sube los archivos.** En el repositorio vacío, **uploading an existing file**, y arrastra TODO el
   contenido de esta carpeta, incluidas las carpetas ocultas `.github/`. Si tu explorador oculta
   `.github`, actívalo para mostrar archivos ocultos, o usa `git`:
   ```bash
   cd trm-pronostico
   git init && git add . && git commit -m "Herramienta de pronóstico de la TRM"
   git branch -M main
   git remote add origin https://github.com/TU_USUARIO/trm-pronostico.git
   git push -u origin main
   ```
3. **Permite que el flujo guarde resultados.** **Settings → Actions → General → Workflow
   permissions**: elige **Read and write permissions** y guarda.
4. **Activa la página.** **Settings → Pages → Build and deployment**: *Source* = **Deploy from a
   branch**, *Branch* = **main**, carpeta **/docs**. Guarda. En uno o dos minutos la página estará en
   `https://TU_USUARIO.github.io/trm-pronostico/`.
5. **Prueba manual.** **Actions → Pronóstico diario de la TRM → Run workflow**. Debe terminar en
   verde. Desde ahí corre solo.

## Cuándo corre

| Hora de Bogotá | Para qué |
|---|---|
| 7:37 p.m. | Ejecución principal: ya existe la foto de las divisas de las 7:00 p.m. |
| 11:17 p.m. | Reintento si la TRM o algún dato aún no estaba publicado |
| 6:17 a.m. | Último reintento antes de la apertura |

GitHub puede retrasar las tareas programadas entre algunos minutos y, en horas de mucha demanda,
más de media hora. Las ejecuciones son idempotentes: si el pronóstico de la sesión ya existe, no se
repite ni se modifica.

Si una ejecución falla, GitHub te envía un correo y la página muestra el motivo en **Salud de los
datos**. Si GitHub desactiva las tareas programadas por inactividad del repositorio, verás un aviso
en la pestaña **Actions** y se reactivan con un clic.

## Qué hace cada noche

1. Actualiza los datos guardados en `data/` (**solo agrega**; si una fuente cambia un dato ya
   guardado, lo conserva y lo reporta como alerta).
2. Toma la **foto de las 7:00 p.m.** de USD/MXN y USD/CLP desde las barras horarias de Yahoo. Así no
   depende de cómo Yahoo fecha sus barras diarias, que cambió sin aviso en el pasado.
3. Completa el registro del pronóstico anterior con la TRM real.
   - **USD/BRL (PTAX):** si el servicio principal del Banco Central de Brasil rechaza la conexión, intenta
     su servicio alternativo (Olinda) y solo lo acepta si coincide con los datos ya guardados. Si la
     PTAX queda vencida (más de 3 días más vieja que la sesión previa), usa como respaldo la foto de las
     7:00 p.m. del real en Yahoo; cada pronóstico registra qué fuente usó (columna `fuente_brl`) y la
     página lo indica. En las pruebas, el respaldo movió el pronóstico en promedio 0,70 pesos.
   - Ninguna variable queda congelada en silencio: si un dato es más de 3 días más viejo que la sesión
     previa, la página lo advierte.
4. Pronostica la próxima sesión y lo agrega a `data/registro_pronosticos.csv`. **Un pronóstico
   registrado nunca se modifica**: el código se detiene si algo intenta cambiarlo.
5. Revisa la calidad de los datos y publica `docs/index.html`, junto con `docs/trm_historica.json`
   (historia completa de la TRM para la gráfica histórica).

## La página

- **Pronóstico vigente** con intervalos del 80% y del 95%.
- **TRM reciente y pronósticos registrados.**
- **Historia de la TRM desde 1991:** ventana elegible por día, mes y año (calendario propio por niveles
  año → mes → día, o escribiendo dd/mm/aaaa), botones rápidos (1 mes a 10 años, desde 2000, todo; el
  elegido queda marcado) y barra deslizante; panel de **detalle reciente** (1 mes, 3 meses o año en
  curso) que no depende de la ventana elegida; resumen de la ventana (inicio, final, cambio, mínimo y máximo con fechas), escala
  logarítmica, sombreado de la banda cambiaria (1994-1999), descarga en CSV y vista **ajustada por
  inflación**: TRM × (IPC de EE. UU. / IPC de Colombia), en pesos del último mes con IPC. El IPC viene
  de la OCDE (`sdmx.oecd.org`) y solo se usa en esta vista; el modelo no lo usa.
- Al pasar el cursor, líneas guía punteadas (horizontal en el valor y vertical en la fecha).
- **Marcador** Ridge vs AR(1) vs "sin cambio", y **salud de los datos**.

## Archivos

| Archivo | Contenido |
|---|---|
| `data/registro_pronosticos.csv` | Historial verificable: cada pronóstico con su hora de generación y, después, la TRM real |
| `data/calibracion.csv` | Historia simulada 2010–hoy (para calibrar los intervalos) y resultados en vivo |
| `data/trm_vigente.csv`, `ptax.csv`, `mercado_eeuu.csv`, `fotos_divisas_19h.csv` | Datos de las fuentes |
| `data/divisas_historicas_corregidas.csv`, `convenciones_yahoo_historicas.csv` | Divisas antes de marzo de 2024, con la corrección de fechas de Yahoo (congeladas) |
| `trm/` | Código |
| `scripts/inicializar.py` | Reconstruye `data/` desde cero (no es necesario: ya viene hecho) |
| `tests/test_herramienta.py` | Pruebas: calendario y repetición histórica sin fugas |

## Metodología (resumen)

- **Objetivo:** cambio porcentual de la TRM de la sesión frente a la anterior.
- **Información:** solo datos con fecha real anterior a la sesión: TRM previas, USD/MXN y USD/CLP a
  las 7:00 p.m. del día anterior, petróleo WTI, DXY, VIX, tasa del Tesoro a 10 años (cierres de EE. UU.)
  y USD/BRL PTAX.
- **Modelo:** Ridge con penalización elegida por validación temporal; referencia AR(1).
- **Intervalos:** AR(1)-GARCH(1,1)-t calibrado por régimen de volatilidad (conformal Mondrian).
- **Evaluación:** 2010–2024, error 3,2% menor que suponer "sin cambio" y 1,4% menor que el AR(1)
  (Diebold-Mariano p = 0,002). Tramo reservado 2025–2026: 1,5% y 0,55% (no significativo). Cobertura
  del intervalo del 95% en 2025–2026: 95,2%.

**Diferencias con el sistema evaluado:**
- La herramienta reestima el modelo cada noche; la evaluación lo hacía cada 21 sesiones. En los días
  de reestimación ambos coinciden exactamente (verificado en las pruebas); en los demás difieren en
  milésimas de punto porcentual.
- Desde marzo de 2024 las divisas vienen de fotos propias de las 7:00 p.m., no de las barras diarias
  corregidas. En la historia ambas coinciden en menos de 0,1%.

**Límite conocido:** la ventaja de Ridge depende sobre todo de USD/MXN de Yahoo, una fuente no
oficial. La página muestra el cociente de error Ridge/AR(1) en ventana móvil; si se mantiene por
encima de 1 durante meses, conviene usar el AR(1) como pronóstico principal.

## Uso local (opcional)

```bash
pip install -r requirements.txt
python -m trm.ejecutar          # una ejecución
python tests/test_herramienta.py
```
