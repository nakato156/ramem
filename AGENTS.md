# Ejecución de tareas pesadas

- Ejecuta en Google Colab los entrenamientos, inferencias, benchmarks y otras tareas que requieran GPU, mucha memoria o cómputo prolongado. Reserva la máquina local para edición, inspección y pruebas ligeras.
- Usa `colab` (Google Colab CLI). Está instalado con `uv tool install google-colab-cli`; consulta `colab <comando> --help` para opciones y `colab sessions` antes de crear una sesión. Si falta autenticación, completa el flujo interactivo de la CLI con el usuario; nunca guardes credenciales en el repositorio.
- Crea una sesión con nombre y el acelerador adecuado, por ejemplo `colab new -s ramem-train --gpu T4`. Comprueba el hardware con `colab status -s ramem-train` y, si corresponde, `colab exec -s ramem-train` con código que compruebe CUDA. La disponibilidad y el consumo dependen de la cuenta; usa recursos proporcionados a la tarea.
- El runtime es remoto y efímero: `colab exec -s ramem-train -f archivo.ipynb --timeout 3600` envía el notebook, pero no sincroniza automáticamente el repositorio ni sus datos. Sube los archivos necesarios con `colab upload`, o utiliza una fuente accesible desde el runtime; ajusta el directorio de trabajo y las rutas antes de ejecutar. Instala allí las dependencias necesarias.
- Guarda y descarga checkpoints, métricas y demás resultados importantes con `colab download` o almacenamiento persistente antes de terminar. No subas secretos ni datos privados sin autorización. Revisa errores y resultados, y libera la sesión creada con `colab stop -s ramem-train` cuando ya no se necesite. No detengas sesiones ajenas sin autorización.

# Arranque y depuración de RaMem V2

- El código de los experimentos de V2 está en la etiqueta de git `slm-v4-run`. La rama conserva sus informes en `experiments/v2/reports/`. Las rutas de `experiments/v2` citadas abajo se refieren a esa etiqueta.
- Reutiliza `experiments/v2/package_pilot.py` para preparar el paquete de Colab. En una sesión nueva verifica la versión de Python, las dependencias y el acceso a las revisiones fijadas de FunctionGemma y EmbeddingGemma antes de lanzar la comparación. Si Hugging Face devuelve un error 401, habilita el secreto de lectura en Colab o usa una copia local verificada de los pesos. Si una subida grande es inestable, divide el archivo en partes y comprueba su huella SHA-256 (algoritmo seguro de resumen de 256 bits) después de reconstruirlo.
- Prueba uno o dos casos de desarrollo de principio a fin antes de lanzar el lote completo. Comprueba que la generación produzca valores finitos, que el lector acepte la llamada nativa y que la consulta devuelva identificadores de mensajes. FunctionGemma produjo valores no finitos en 16 bits en la T4 del piloto. En ese entorno, usa 32 bits como punto de partida y aplica la misma precisión a ambos modelos para compararlos.
- Reutiliza el contrato común de `experiments/v2/plans.py` y los adaptadores de `experiments/v2/pilot.py`. FunctionGemma puede cerrar una llamada válida con `<start_function_response>`. La revisión de SmolLM2 de Chloemp recibe la declaración de herramientas en el mensaje de sistema y, con la versión fijada de Transformers, necesita `extra_special_tokens={}` al cargar el tokenizador. Una llamada válida todavía puede seleccionar filtros incorrectos. Comprueba la evidencia recuperada por separado.
- Si `colab exec` pierde la conexión, revisa el registro y los archivos parciales del entorno remoto antes de relanzar. El proceso puede seguir activo. Para ejecuciones largas, guarda el progreso por lote y verifica localmente los archivos descargados antes de detener la sesión. Confirma el apagado con `colab sessions`.
- Reutiliza las particiones congeladas del piloto y valida sus huellas antes de inferir. Usa desarrollo para depurar y vuelve a auditar después de combinar o transformar fuentes. Compara el solapamiento en ambas direcciones y conserva juntas las variantes de una misma historia. La semilla 42 permite reproducir la asignación inicial. El manifiesto fija qué ejemplos contiene cada archivo.

# Escritura de documentación

- Usa palabras claras y directas. Prefiere términos completos cuando faciliten la comprensión.
- Define cada acrónimo, abreviatura o etiqueta de nomenclatura antes de utilizarlo; por ejemplo, explica el significado de `SERO`, `E1` o `E6` antes de mencionarlos como identificadores. No introduzcas etiquetas que no sean necesarias.

# Commits

- Usa Conventional Commits: comienza el asunto con un tipo como `feat:`, `fix:`, `docs:`, `refactor:` o `test:`, seguido de una descripción breve en inglés y en imperativo. Añade un alcance entre paréntesis cuando aporte claridad, por ejemplo `fix(retrieval):`.
- Agrupa los cambios relacionados en commits pequeños y coherentes.
