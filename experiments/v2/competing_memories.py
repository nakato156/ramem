"""Historias sintéticas para distinguir versiones, entidades y datos sin confirmar."""

from topic_retrieval import QUERIES, cases

# Versión inicial, corrección, otro asunto, sugerencia sin confirmar del asistente.
# Las preguntas piden la versión vigente, la inicial, el otro asunto y dos datos ausentes.
STORIES = {
    "tren": (
        "Mi tren a Cusco sale a las siete de la mañana.",
        "Corrijo la salida del tren a Cusco. Ahora es a las nueve y media de la mañana.",
        "El tren a Puno sale a las seis de la tarde.",
        "Para Cusco podrías escoger el asiento 14.",
        "¿A qué hora te dije que sale ahora mi tren a Cusco?",
        "¿Qué hora te había dado primero para el tren a Cusco?",
        "¿Qué horario te di para mi tren a Puno?",
        "¿Qué asiento te confirmé que reservé para Cusco?",
        "¿Qué precio te dije que pagué por el tren a Cusco?",
    ),
    "presupuesto": (
        "Para el monitor puedo gastar hasta 900 soles.",
        "Cambio de planes, mi tope para el monitor queda en 750 soles.",
        "Mi límite para el micrófono es de 200 soles.",
        "Te recomiendo el monitor Vela de 24 pulgadas.",
        "¿Cuánto puedo gastar en el monitor según mi última indicación?",
        "¿Cuál era mi presupuesto inicial para el monitor?",
        "¿Qué tope te puse para el micrófono?",
        "¿Qué marca de monitor dije que elegí?",
        "¿Cuánto dije que pagué por el envío del monitor?",
    ),
    "pedidos": (
        "El código del paquete de libros es LB-731.",
        "Anoté mal el código de los libros, el correcto es LB-713.",
        "El pedido LB-732 contiene las cortinas.",
        "Para los libros podrías elegir el envío urgente.",
        "¿Cuál es el código correcto de mi paquete de libros?",
        "¿Qué código equivocado te pasé primero para los libros?",
        "¿Qué te dije que contiene el pedido LB-732?",
        "¿Qué modalidad de envío confirmé para los libros?",
        "¿En qué fecha te dije que llegaba el paquete de libros?",
    ),
    "charla": (
        "Invité a Ana Ríos para abrir la charla de robótica.",
        "En lugar de Ana, quien abrirá la charla de robótica es Elena Paz.",
        "Ana Ríos moderará la mesa de lingüística.",
        "Podrías invitar a Luis Mora para cerrar la charla de robótica.",
        "¿Quién quedó finalmente para abrir mi charla de robótica?",
        "¿A quién invité inicialmente a abrir la charla de robótica?",
        "¿Qué papel le di a Ana Ríos en lingüística?",
        "¿Quién te confirmé que cerraría la charla de robótica?",
        "¿Qué aforo te indiqué para la charla de robótica?",
    ),
    "difusion": (
        "Mi primera idea con modelos de difusión era colorear retratos familiares.",
        "Dejé esa idea. Ahora usaré modelos de difusión para restaurar mapas dañados.",
        "Para la difusión de noticias quiero un boletín semanal.",
        "Para tu modelo de difusión podrías usar fotografías de satélite como datos.",
        "¿Para qué te dije que voy a usar ahora los diffusion models?",
        "¿Cuál fue mi primera idea sobre los modelos de difusión?",
        "¿Cómo quería organizar la difusión de noticias?",
        "¿Qué datos dije que elegí para entrenar el modelo de difusión?",
        "¿Cuántas horas te dije que tardó mi modelo de difusión en entrenar?",
    ),
    "ensayo": (
        "Nuestro ensayo de coro es en la sala Norte.",
        "El ensayo del coro se trasladó a la sala Nube.",
        "El ensayo de teatro sigue en la sala Norte.",
        "Para el coro podrías llevar un teclado eléctrico.",
        "¿Dónde quedó el ensayo del coro al final?",
        "¿Dónde iba a ensayar mi coro originalmente?",
        "¿Qué sala indiqué para el ensayo de teatro?",
        "¿Qué instrumento confirmé que llevaría al ensayo del coro?",
        "¿Qué día dije que sería el ensayo del coro?",
    ),
    "respaldo": (
        "Guardé el respaldo del proyecto Delta en el disco azul.",
        "Moví la copia de seguridad de Delta al disco rojo y borré la anterior.",
        "El disco verde guarda el proyecto Dalia.",
        "Para Delta podrías programar copias cada viernes.",
        "¿Dónde está mi último backup de Delta?",
        "¿En qué disco tenía antes mi copia de Delta?",
        "¿Qué proyecto te dije que guarda el disco verde?",
        "¿Con qué frecuencia dije que programé los respaldos de Delta?",
        "¿Qué tamaño te indiqué para la copia de Delta?",
    ),
    "vivero": (
        "Reservé 30 plantones de pino para la parcela sur.",
        "Actualizo la reserva de pinos de la parcela sur a 45 plantones.",
        "Para la parcela norte reservé 35 pinos.",
        "Para la parcela sur te sugiero abono orgánico.",
        "¿Cuántos pinos dejé reservados al final para el sur?",
        "¿Qué cantidad de pinos reservé originalmente para el sur?",
        "¿Cuántos pinos reservé para la parcela norte?",
        "¿Qué abono dije que compré para la parcela sur?",
        "¿Qué precio por pino mencioné para la reserva del sur?",
    ),
    "archivo": (
        "Llamé al informe anual balance_v1.pdf.",
        "Renombré el informe anual a cierre_final.pdf.",
        "El archivo balance_v2.pdf corresponde al informe trimestral.",
        "Para el informe anual te sugiero una portada verde.",
        "¿Cómo se llama ahora mi informe anual?",
        "¿Qué nombre tenía mi informe anual antes de renombrarlo?",
        "¿A qué informe corresponde balance_v2.pdf?",
        "¿Qué color de portada confirmé para el informe anual?",
        "¿Cuántas páginas dije que tenía el informe anual?",
    ),
    "carrera": (
        "Me apunté a la carrera de Lima con el dorsal 142.",
        "Me reasignaron el dorsal 124 para la carrera de Lima.",
        "Mi dorsal para la carrera de Ica es el 143.",
        "Para Lima te recomendaría correr con zapatillas ligeras.",
        "¿Qué dorsal me quedó en Lima?",
        "¿Qué dorsal te comenté que tenía al principio en Lima?",
        "¿Qué dorsal te di para la carrera de Ica?",
        "¿Qué calzado te confirmé que elegí para correr en Lima?",
        "¿Qué distancia te dije que correría en Lima?",
    ),
}

KINDS = ("vigente", "inicial", "otro", "sugerencia", "ausente")


def competing_cases():
    for name, (old, new, other, advice, *questions) in STORIES.items():
        story = dict(
            id=name,
            es=old,
            distractor=other,
            assistant=advice,
            queries=dict(zip(QUERIES, questions, strict=True)),
        )
        # Reutilizar el mismo fondo del diagnóstico temático. Variar posición y sesión.
        base = next(cases(story))
        first, second = sorted((base["evidence"][0], base["distractor"]))
        third = base["assistant"] - 1
        for key, text in ((first, old), (second, new), (third, other)):
            base["history"][key]["content"] = text
        for kind, question, key in zip(
            KINDS, questions, (second, first, third, None, None), strict=True
        ):
            yield dict(
                base,
                id=f"{name}/{kind}",
                category=kind,
                form="competition",
                query=question,
                evidence=[] if key is None else [key],
                need="absence" if key is None else "evidence",
                distractor=second if key == first else first,
            )
