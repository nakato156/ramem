# Tarea adicional · Generadores pequeños intercambiables

**Objetivo.** Evaluar modelos pequeños de lenguaje (SLM por sus siglas en inglés) capaces de usar el [contrato de evidencia](README.md) en la máquina de destino. Se propone empezar por Qwen2.5 y conservar LFM2.5 como alternativa de menor tamaño. La selección se basa en documentación y presupuesto de memoria. Sigue pendiente medir calidad, velocidad y consumo real.

## Equipo y candidatos

El equipo local tiene una unidad de procesamiento gráfico (GPU) NVIDIA GeForce GTX 1650 con 4.096 mebibytes (MiB) de memoria de vídeo. Al inspeccionarlo había 3.687 MiB libres. El paquete llama-cpp-python 0.3.34 detectó aceleración mediante CUDA, la plataforma de NVIDIA. No se cargaron los pesos de estos candidatos. El formato binario de modelos de llama.cpp (GGUF) permite usar la cuantización de cuatro bits denominada Q4_K_M.

| Candidato | Archivo oficial | Pesos en MiB | Caché estimada a 4.096 tokens | Pesos y caché |
|---|---|---:|---:|---:|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | [Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1.066 | 112 MiB | 1.178 MiB |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | [Q4_K_M](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/8ed288026e23958ad9dfa92d53ed773a8eee7125) | 697 | 48 MiB | 745 MiB |

Ambas fichas declaran español. Qwen usa licencia Apache 2.0 y una arquitectura de atención convencional, conveniente como primer contraste frente al generador actual. Liquid declara licencia LFM1.0 y combina bloques de convolución y atención. Verificar sus condiciones antes de distribución y comprobar que la versión instalada reconoce la arquitectura y su plantilla.

Para una secuencia se estiman los bytes de caché de claves y valores con dos matrices por capa de atención, dos bytes por elemento, longitud, número de capas, cabezas de clave y valor y dimensión de cabeza. La [configuración de Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json) aporta 28 capas, dos cabezas y dimensión 128. La [configuración de Liquid](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/b9d816ab510f9a28dca37cb182e9da8b0226e13c/config.json) aporta seis capas de atención, ocho cabezas y dimensión 64. Las cifras excluyen estado convolucional, área de trabajo, controlador, alineación y otros modelos. El tamaño del archivo aproxima los pesos. **No representa el pico de memoria.**

### Archivos fijados para reproducibilidad

| Archivo | Bytes | Huella SHA-256 |
|---|---:|---|
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1.117.320.736 | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| `LFM2.5-1.2B-Instruct-Q4_K_M.gguf` | 730.895.168 | `b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5` |

Son huellas publicadas por los repositorios de origen. Compararlas con el archivo descargado antes de utilizarlo.

## Cómo aislar el modelo

La aplicación ya tiene una interfaz de generación. Se aisló la carpeta administrada por modelo y revisión, preservando la instalación predeterminada. El diagnóstico `ramem doctor` examina la ruta configurada. Un archivo externo sin manifiesto de RaMem seguirá figurando como no verificado por el gestor, aunque su huella se haya comprobado por separado. La descarga administrada requiere un manifiesto propio de RaMem. Para un archivo externo se usa la ruta explícita. El siguiente ejemplo es un perfil de prueba, con recuperación semántica en el procesador central para reservar memoria de vídeo. Sustituir la ruta ilustrativa por la del archivo verificado.

```yaml
retrieval:
  embedding_device: cpu
generation:
  provider: llama_cpp
  model_id: Qwen/Qwen2.5-1.5B-Instruct-GGUF
  model_revision: 91cad51170dc346986eccefdc2dd33a9da36ead9
  gguf_path: /ruta/qwen2.5-1.5b-instruct-q4_k_m.gguf
  context_length: 4096
  max_new_tokens: 128
  gpu_layers: -1
  temperature: 0
```

El perfil conserva el recuperador predeterminado del servicio. La comparación de generadores debe reutilizar candidatos congelados para no confundir cambios de recuperación y de modelo. El proveedor adapta la plantilla de conversación y el tokenizador. La gestión del historial, la selección de evidencia, las citas y la evaluación deben seguir siendo comunes.

## Criterios de cierre de la tarea

- [x] Identificar equipo, candidatos, compatibilidad declarada con español, revisiones y tamaño.
- [x] Separar rutas y verificar la selección con implementaciones simuladas.
- [ ] En Colab comprobar los dos casos iniciales y luego comparar con los pesos actuales sin ajuste fino. Medir la calidad del modelo cuantizado y, por separado, la de la revisión previa a cuantización. Mantener el contexto efectivo de 4.096 tokens y revisar posibles recortes por tokenizador.
- [ ] Comprobar en la GTX 1650 el consumo real de una conversación con el perfil de despliegue cuando esté habilitada la inferencia local. Medir memoria máxima de todo el proceso, tiempo al primer símbolo y velocidad sostenida. Proponer un margen libre de 512 MiB bajo carga normal del escritorio, sin agotar la memoria ni degradar a ejecución parcial de forma silenciosa. La ejecución en Colab no certifica esa compatibilidad.
- [ ] Aplicar los mismos criterios de evidencia, abstención y validación humana del [plan de datos](README.md). Si ningún candidato mejora las limitaciones, conservar el generador actual y revisar el método antes de entrenar.
