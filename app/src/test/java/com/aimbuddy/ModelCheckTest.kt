package com.aimbuddy

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * An NCNN model run at a size it was not made for can crash, so the check runs it at the stated size alone when there
 * is one, and a TFLite model, which says its own size, is never given one.
 */
class ModelCheckTest {

    private val ncnn = ModelFiles.Ncnn("/m/model.param", "/m/model.bin")

    @Test
    fun aStatedSizeIsTheOnlyOneTried() {
        assertEquals(listOf(640), ModelCheck.sizesToTry(ncnn, declaredSize = 640))
    }

    @Test
    fun anNcnnModelWithoutASizeIsTriedAtTheCommonOnesStartingWithTheAppsOwn() {
        assertEquals(listOf(256, 320, 640, 416, 384, 512), ModelCheck.sizesToTry(ncnn, declaredSize = 0))
    }

    @Test
    fun aTfliteModelIsGivenNoSize() {
        assertEquals(listOf(0), ModelCheck.sizesToTry(ModelFiles.Tflite("/m/model.tflite"), declaredSize = 320))
    }
}
