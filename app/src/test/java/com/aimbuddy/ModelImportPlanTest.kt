package com.aimbuddy

import com.aimbuddy.ModelImportPlan.Planned
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** One pick of files must become the models the player meant, and files that make no model must be named. */
class ModelImportPlanTest {

    private fun namesOf(plan: ModelImportPlan.Plan) = plan.models.map { model ->
        when (model) {
            is Planned.Tflite -> "tflite ${model.name}: ${model.model.name} + ${model.description?.name}"
            is Planned.Ncnn -> "ncnn ${model.name}: ${model.param.name} ${model.bin.name} + ${model.description?.name}"
        }
    }

    @Test
    fun anUltralyticsExportFolderIsOneModelWithItsMetadata() {
        val plan = ModelImportPlan.plan(listOf("metadata.yaml", "model.ncnn.bin", "model.ncnn.param"))
        assertEquals(listOf("ncnn model: model.ncnn.param model.ncnn.bin + metadata.yaml"), namesOf(plan))
        assertTrue(plan.leftOver.isEmpty())
    }

    @Test
    fun aParamAndABinOfDifferentNamesAreStillOnePair() {
        val plan = ModelImportPlan.plan(listOf("enemy.bin", "best.param"))
        assertEquals(listOf("ncnn best: best.param enemy.bin + null"), namesOf(plan))
    }

    @Test
    fun severalModelsArePairedByName() {
        val plan = ModelImportPlan.plan(
            listOf("a.param", "b.bin", "b.param", "a.bin", "c.tflite", "a.json", "b.json")
        )
        assertEquals(
            listOf(
                "tflite c: c.tflite + null",
                "ncnn a: a.param a.bin + a.json",
                "ncnn b: b.param b.bin + b.json",
            ),
            namesOf(plan),
        )
        assertTrue(plan.leftOver.isEmpty())
    }

    @Test
    fun aParamWithoutItsBinIsLeftOver() {
        val plan = ModelImportPlan.plan(listOf("model.param"))
        assertTrue(plan.models.isEmpty())
        assertEquals(listOf("model.param"), plan.leftOver.map { it.name })
    }

    @Test
    fun aDescriptionIsNotGuessedAmongSeveralModels() {
        val plan = ModelImportPlan.plan(listOf("x.tflite", "y.tflite", "metadata.yaml"))
        assertEquals(listOf("tflite x: x.tflite + null", "tflite y: y.tflite + null"), namesOf(plan))
        assertEquals(listOf("metadata.yaml"), plan.leftOver.map { it.name })
    }

    @Test
    fun theSizeIsReadFromUltralyticsMetadataInEitherLayout() {
        assertEquals(640, ModelImportPlan.sizeFromUltralyticsMetadata("task: detect\nimgsz:\n- 640\n- 640\nnames:\n  0: person\n"))
        assertEquals(320, ModelImportPlan.sizeFromUltralyticsMetadata("imgsz: [320, 320]\n"))
        assertEquals(0, ModelImportPlan.sizeFromUltralyticsMetadata("task: detect\nstride: 32\n"))
    }
}
