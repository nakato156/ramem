# Documentación de RAMEM

RAMEM V1 implementa una CLI conversacional local con memoria RAG. La corrida en
GPU de LoCoMo y LongMemEval está archivada. El estado de publicación se sigue
en el [checklist de release](release.md).

## Uso y arquitectura

- [Instalación y uso](../README.md)
- [Arquitectura](architecture.md), [configuración](configuration.md) y [almacenamiento](storage-format.md)
- [Gobernanza de datos](data_governance.md) y [decisiones técnicas](adr/README.md)
- [Demo de conversaciones](demo.md)

## Evaluación y planificación

- [Evaluación de memoria y resultados](memory-evaluation.md)
- [Segunda versión de RaMem](ramem-v2.md) y [piloto de recuperación](archive/ramem-v2-piloto.md)
- [Ajuste del generador pequeño](../experiments/slm-finetune/README.md)
- [Protocolo experimental](experiment_protocol.md) y [evaluación opcional con Ragas](ragas-evaluation.md)
- [Tareas pendientes de RAMEM V1](planning/ramem-v1-evaluation-backlog.md)
- [Ficha del generador](model-card.md)
- [Entrenamiento en Lightning](operations/lightning-training.md) y [evaluación externa del generador](operations/external-generation-evaluation.md)

## Archivo histórico

- [Traspaso de RAMEM V1 del 25 de julio de 2026](archive/ramem-v1-handoff-2026-07-25.md)
- [Resumen del ajuste del generador](archive/resume-fase1.md)
- [Piloto de recuperación documental en MIRACL](archive/retrieval_evaluation.md)
- [Plan original de LoCoMo y LongMemEval](archive/plan-eval-locomo-longmemeval.md)
- [Comparación base de generadores pequeños](archive/slm-comparison.md)
- [Informe de los ajustes V1 a V3 y pilotos de V4](archive/slm-finetune-informe-v1-v3.md)
- [Traspaso de V2 y del corpus V3 del 16 de diciembre de 2026](archive/ramem-v2-v3-handoff-2026-12-16.md)
