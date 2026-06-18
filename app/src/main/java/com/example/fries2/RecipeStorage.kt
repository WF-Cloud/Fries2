package com.example.fries2

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

data class SavedRecipe(
    val id: Long,
    val ingredients: String,
    val recipeText: String
)

object RecipeStorage {

    private const val PREFS_NAME = "saved_recipes"
    private const val KEY_RECIPES = "recipes"

    fun saveRecipe(context: Context, ingredients: String, recipeText: String) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val existing = getRecipes(context)
        val newRecipe = SavedRecipe(
            id = System.currentTimeMillis(),
            ingredients = ingredients,
            recipeText = recipeText
        )
        val updated = existing + newRecipe
        val jsonArray = JSONArray()
        updated.forEach { recipe ->
            jsonArray.put(JSONObject().apply {
                put("id", recipe.id)
                put("ingredients", recipe.ingredients)
                put("recipeText", recipe.recipeText)
            })
        }
        prefs.edit().putString(KEY_RECIPES, jsonArray.toString()).apply()
    }

    fun getRecipes(context: Context): List<SavedRecipe> {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val json = prefs.getString(KEY_RECIPES, null) ?: return emptyList()
        val jsonArray = JSONArray(json)
        val recipes = mutableListOf<SavedRecipe>()
        for (i in 0 until jsonArray.length()) {
            val obj = jsonArray.getJSONObject(i)
            recipes.add(
                SavedRecipe(
                    id = obj.getLong("id"),
                    ingredients = obj.getString("ingredients"),
                    recipeText = obj.getString("recipeText")
                )
            )
        }
        return recipes
    }

    fun deleteRecipe(context: Context, id: Long) {
        val updated = getRecipes(context).filter { it.id != id }
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val jsonArray = JSONArray()
        updated.forEach { recipe ->
            jsonArray.put(JSONObject().apply {
                put("id", recipe.id)
                put("ingredients", recipe.ingredients)
                put("recipeText", recipe.recipeText)
            })
        }
        prefs.edit().putString(KEY_RECIPES, jsonArray.toString()).apply()
    }
}