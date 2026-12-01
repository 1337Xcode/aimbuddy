package com.aimbuddy

/**
 * Sorts the files the player picked in one go into the models they make up.
 *
 * A `.tflite` file is a model of its own. A `.param` file goes with the `.bin` file of the same name, or with the only
 * `.bin` left when one of each is left. A description goes with the model of its name, or with the only model picked:
 * an AimBuddy `model.json`, or the `metadata.yaml` that an Ultralytics export writes beside its files.
 */
object ModelImportPlan {
    /** One picked file: where it is in the pick, and its name. */
    data class Picked(val index: Int, val name: String) {
        val extension: String get() = name.substringAfterLast('.', "").lowercase()
        val base: String get() = name.substringBeforeLast('.')
    }

    /** One model to import, with the files it is made of. */
    sealed class Planned {
        abstract val name: String
        abstract val description: Picked?

        data class Tflite(override val name: String, val model: Picked, override val description: Picked?) : Planned()
        data class Ncnn(override val name: String, val param: Picked, val bin: Picked, override val description: Picked?) :
            Planned()
    }

    /** The models found in a pick, and the files that belong to none (a `.param` without its `.bin`, a stray file). */
    data class Plan(val models: List<Planned>, val leftOver: List<Picked>)

    private val DESCRIPTION_EXTENSIONS = setOf("json", "yaml", "yml")

    /** Ultralytics writes `model.ncnn.param` and `model.ncnn.bin`; the model is called `model`. */
    private const val NCNN_EXPORT_SUFFIX = ".ncnn"

    fun plan(names: List<String>): Plan {
        val picked = names.mapIndexed { index, name -> Picked(index, name) }
        val tflites = picked.filter { it.extension == "tflite" }
        val params = picked.filter { it.extension == "param" }.toMutableList()
        val bins = picked.filter { it.extension == "bin" }.toMutableList()
        val descriptions = picked.filter { it.extension in DESCRIPTION_EXTENSIONS }

        // pairs by name first; then one of each that is left over is a pair whatever the names
        val pairs = mutableListOf<Pair<Picked, Picked>>()
        for (param in params.toList()) {
            val bin = bins.firstOrNull { it.base.equals(param.base, ignoreCase = true) } ?: continue
            pairs += param to bin
            params -= param
            bins -= bin
        }
        if (params.size == 1 && bins.size == 1) {
            pairs += params.removeAt(0) to bins.removeAt(0)
        }

        val bare = tflites.map { Planned.Tflite(it.base, it, null) } +
            pairs.map { (param, bin) -> Planned.Ncnn(param.base.removeSuffix(NCNN_EXPORT_SUFFIX), param, bin, null) }
        val models = bare.map { model -> withDescription(model, descriptionFor(model, bare.size, descriptions)) }
        val used = models.flatMap { filesOf(it) }.toSet()
        return Plan(models, picked.filter { it !in used })
    }

    /**
     * The picture size an Ultralytics `metadata.yaml` gives (`imgsz: [640, 640]` or as a list over the next lines),
     * or 0 when it gives none. Only that key is read; the file is not otherwise parsed.
     */
    fun sizeFromUltralyticsMetadata(text: String): Int {
        val lines = text.lines()
        val at = lines.indexOfFirst { it.trimStart().startsWith("imgsz:") }
        if (at < 0) {
            return 0
        }
        val inline = lines[at].substringAfter("imgsz:")
        val firstNumber = Regex("\\d+")   // the first whole number: the size, or the height of [height, width]
        val found = firstNumber.find(inline) ?: lines.getOrNull(at + 1)?.let { firstNumber.find(it) }
        return found?.value?.toIntOrNull() ?: 0
    }

    private fun descriptionFor(model: Planned, modelCount: Int, descriptions: List<Picked>): Picked? {
        val ownName = descriptions.firstOrNull { it.base.equals(model.name, ignoreCase = true) }
        return ownName ?: descriptions.singleOrNull()?.takeIf { modelCount == 1 }
    }

    private fun withDescription(model: Planned, description: Picked?): Planned = when (model) {
        is Planned.Tflite -> model.copy(description = description)
        is Planned.Ncnn -> model.copy(description = description)
    }

    private fun filesOf(model: Planned): List<Picked> = when (model) {
        is Planned.Tflite -> listOfNotNull(model.model, model.description)
        is Planned.Ncnn -> listOfNotNull(model.param, model.bin, model.description)
    }
}
