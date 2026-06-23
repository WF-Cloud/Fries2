package com.example.fries2


import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.navigation.NavController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import coil.compose.AsyncImage
import com.example.fries2.ui.theme.Fries2Theme
import com.example.fries2.ui.theme.FriesYellow
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject

data class DetectionResult(
    val label: String,
    val confidence: Float
)



class IngredientClassifier(private val context: Context) {

    private var interpreter: Interpreter? = null

    private val INPUT_SIZE = 640
    private val NUM_CHANNELS = 3
    private val PIXEL_SIZE = 4

    init {
        interpreter = Interpreter(loadModelFile())
    }

    private fun loadModelFile(): MappedByteBuffer {
        val assetFileDescriptor = context.assets.openFd("best_float16.tflite")
        val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            assetFileDescriptor.startOffset,
            assetFileDescriptor.declaredLength
        )
    }

    fun classifyFromUri(uri: Uri): List<DetectionResult> {
        val originalBitmap = MediaStore.Images.Media.getBitmap(context.contentResolver, uri)

        // First crop the wide rectangular photo into a perfect center square
        val squareBitmap = cropToSquare(originalBitmap)

        // Then safely shrink that square down to the 640x640 size the model needs
        val resized = Bitmap.createScaledBitmap(squareBitmap, INPUT_SIZE, INPUT_SIZE, true)

        return runInference(resized)
    }

    fun classifyLiveFrame(bitmap: Bitmap): List<DetectionResult> {
        // Center crop the live streaming frame to prevent stretching
        val squareBitmap = cropToSquare(bitmap)
        // Scale to 640x640 for the model
        val resized = Bitmap.createScaledBitmap(squareBitmap, INPUT_SIZE, INPUT_SIZE, true)
        return runInference(resized)
    }

    private fun cropToSquare(bitmap: Bitmap): Bitmap {
        val width = bitmap.width
        val height = bitmap.height
        val newDimension = Math.min(width, height)

        val cropW = (width - newDimension) / 2
        val cropH = (height - newDimension) / 2

        return Bitmap.createBitmap(bitmap, cropW, cropH, newDimension, newDimension)
    }

    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(
            1 * INPUT_SIZE * INPUT_SIZE * NUM_CHANNELS * PIXEL_SIZE
        )
        byteBuffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        for (pixel in pixels) {
            // BLUE channel first
            byteBuffer.putFloat(((pixel and 0xFF) / 255.0f))

            // GREEN channel stays in the middle
            byteBuffer.putFloat(((pixel shr 8) and 0xFF) / 255.0f)

            // RED channel last
            byteBuffer.putFloat(((pixel shr 16) and 0xFF) / 255.0f)
        }
        return byteBuffer
    }

    private fun runInference(bitmap: Bitmap): List<DetectionResult> {
        val inputBuffer = bitmapToByteBuffer(bitmap)
        val outputArray = Array(1) { Array(124) { FloatArray(8400) } }
        interpreter?.run(inputBuffer, outputArray)
        return parseResults(outputArray)
    }

    private fun parseResults(
        output: Array<Array<FloatArray>>,
        confThreshold: Float = 0.225f
    ): List<DetectionResult> {
        val results = mutableListOf<DetectionResult>()
        val numDetections = 8400
        val numClasses = 120

        for (i in 0 until numDetections) {
            var bestScore = 0f
            var bestClassId = -1

            for (c in 0 until numClasses) {
                val score = output[0][4 + c][i]
                if (score > bestScore) {
                    bestScore = score
                    bestClassId = c
                }
            }

            if (bestScore > confThreshold && bestClassId >= 0) {
                results.add(
                    DetectionResult(
                        label = LABELS.getOrElse(bestClassId) { "Class $bestClassId" },
                        confidence = bestScore
                    )
                )
            }
        }

        return results
            .sortedByDescending { it.confidence }
            .distinctBy { it.label }
            .take(10)
    }

    fun close() {
        interpreter?.close()
    }

    companion object {
        val LABELS = listOf(
            "Akabare Khursani",
            "Apple",
            "Artichoke",
            "Ash Gourd -Kubhindo-",
            "Asparagus -Kurilo-",
            "Avocado",
            "Bacon",
            "Bamboo Shoots -Tama-",
            "Banana",
            "Beans",
            "Beaten Rice -Chiura-",
            "Beef",
            "Beetroot",
            "Bethu ko Saag",
            "Bitter Gourd",
            "Black Lentils",
            "Black beans",
            "Bottle Gourd -Lauka-",
            "Bread",
            "Brinjal",
            "Broad Beans -Bakullo-",
            "Broccoli",
            "Buff Meat",
            "Butter",
            "Cabbage",
            "Capsicum",
            "Carrot",
            "Cassava -Ghar Tarul-",
            "Cauliflower",
            "Chayote-iskus-",
            "Cheese",
            "Chicken",
            "Chicken Gizzards",
            "Chickpeas",
            "Chili Pepper -Khursani-",
            "Chili Powder",
            "Chowmein Noodles",
            "Cinnamon",
            "Coriander -Dhaniya-",
            "Corn",
            "Cornflakes",
            "Crab Meat",
            "Cucumber",
            "Egg",
            "Farsi ko Munta",
            "Fiddlehead Ferns -Niguro-",
            "Fish",
            "Garden Peas",
            "Garden cress-Chamsur ko saag-",
            "Garlic",
            "Ginger",
            "Green Brinjal",
            "Green Lentils",
            "Green Mint -Pudina-",
            "Green Peas",
            "Green Soyabean -Hariyo Bhatmas-",
            "Gundruk",
            "Ham",
            "Ice",
            "Jack Fruit",
            "Ketchup",
            "Lapsi -Nepali Hog Plum-",
            "Lemon -Nimbu-",
            "Lime -Kagati-",
            "Long Beans -Bodi-",
            "Masyaura",
            "Milk",
            "Minced Meat",
            "Moringa Leaves -Sajyun ko Munta-",
            "Mushroom",
            "Mutton",
            "Nutrela -Soya Chunks-",
            "Okra -Bhindi-",
            "Olive Oil",
            "Onion",
            "Onion Leaves",
            "Orange",
            "Palak -Indian Spinach-",
            "Palungo -Nepali Spinach-",
            "Paneer",
            "Papaya",
            "Pea",
            "Pear",
            "Pointed Gourd -Chuche Karela-",
            "Pork",
            "Potato",
            "Pumpkin -Farsi-",
            "Radish",
            "Rahar ko Daal",
            "Rayo ko Saag",
            "Red Beans",
            "Red Lentils",
            "Rice -Chamal-",
            "Sajjyun -Moringa Drumsticks-",
            "Salt",
            "Sausage",
            "Snake Gourd -Chichindo-",
            "Soy Sauce",
            "Soyabean -Bhatmas-",
            "Sponge Gourd -Ghiraula-",
            "Stinging Nettle -Sisnu-",
            "Strawberry",
            "Sugar",
            "Sweet Potato -Suthuni-",
            "Taro Leaves -Karkalo-",
            "Taro Root-Pidalu-",
            "Thukpa Noodles",
            "Tofu",
            "Tomato",
            "Tori ko Saag",
            "Tree Tomato -Rukh Tamatar-",
            "Turnip",
            "Wallnut",
            "Water Melon",
            "Wheat",
            "Yellow Lentils",
            "kimchi",
            "mayonnaise",
            "noodle",
            "seaweed"
        )
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        installSplashScreen()
        setContent {
            Fries2Theme {
                AppNavigation()
            }
        }
    }
}

@Composable
fun AppNavigation() {
    val navController = rememberNavController()

    NavHost(
        navController = navController,
        startDestination = "home",
        modifier = Modifier.windowInsetsPadding(WindowInsets.safeDrawing)
    ) {
        composable("home") { HomeScreen(navController) }
        composable("camera") { CameraScreen(navController) }
        composable("recipe/{ingredients}") { backStackEntry ->
            val ingredients = backStackEntry.arguments?.getString("ingredients") ?: ""
            RecipeScreen(navController, ingredients)
        }
        composable("saved") { SavedRecipesScreen(navController) }
    }
}

@Composable
fun HomeScreen(navController: NavController) {
    // The whole screen is now dark, no popup box needed!
    Box(modifier = Modifier.fillMaxSize().background(Color(0xFF1A1A1A))) {

        // --- MAIN CONTENT AREA ---
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 24.dp)
                .padding(bottom = 100.dp) // Leave space for the bottom nav bar
                .verticalScroll(rememberScrollState()),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Spacer(modifier = Modifier.height(60.dp))

            Text(
                text = "Welcome to FRIES",
                color = Color.White,
                fontSize = 28.sp,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = "Your AI Kitchen Assistant",
                color = FriesYellow,
                fontSize = 16.sp,
                fontWeight = FontWeight.Medium
            )

            Spacer(modifier = Modifier.height(48.dp))

            // Steps directly on the screen! No card, no checkbox.
            TutorialStep(icon = "📸", title = "1. Live Scan", description = "Point your camera at any ingredients to see the AI detect them in real-time.")
            Spacer(modifier = Modifier.height(24.dp))
            TutorialStep(icon = "🔒", title = "2. Snap & Lock", description = "Got a good angle? Tap Snap to lock ingredients or pick a photo from gallery.")
            Spacer(modifier = Modifier.height(24.dp))
            TutorialStep(icon = "🍳", title = "3. Generate Recipe", description = "Hit generate and let the AI build a custom, step-by-step recipe just for you!")


        }

        // --- BOTTOM NAVIGATION BAR (Always visible!) ---
        Surface(
            color = FriesYellow,
            shape = RoundedCornerShape(26.dp),
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 50.dp)
        ) {
            Row(
                modifier = Modifier.padding(5.dp),
                horizontalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                Button(
                    onClick = { navController.navigate("home") },
                    colors = ButtonDefaults.buttonColors(containerColor = FriesYellow, contentColor = Color.Black)
                ) {
                    Image(painter = painterResource(id = R.drawable.home), contentDescription = "Go home", modifier = Modifier.size(40.dp))
                }
                Button(
                    onClick = { navController.navigate("camera") },
                    colors = ButtonDefaults.buttonColors(containerColor = FriesYellow, contentColor = Color.Black)
                ) {
                    Image(painter = painterResource(id = R.drawable.scan), contentDescription = "Take Picture", modifier = Modifier.size(40.dp))
                }
                Button(
                    onClick = { navController.navigate("saved") },
                    colors = ButtonDefaults.buttonColors(containerColor = FriesYellow, contentColor = Color.Black)
                ) {
                    Image(painter = painterResource(id = R.drawable.bookmark), contentDescription = "Saved Recipes", modifier = Modifier.size(30.dp))
                }
            }
        }
    }
}

@Composable
fun CameraScreen(navController: NavController) {
    val context = LocalContext.current
    val lifecycleOwner = androidx.lifecycle.compose.LocalLifecycleOwner.current
    val scope = rememberCoroutineScope() // Added for background gallery processing

    // --- State Variables ---
    var isCaptured by remember { mutableStateOf(false) }
    var capturedPhotoUri by remember { mutableStateOf<Uri?>(null) }

    var liveResults by remember { mutableStateOf<List<DetectionResult>>(emptyList()) }
    var lockedResults by remember { mutableStateOf<List<DetectionResult>>(emptyList()) }
    var isTakingPicture by remember { mutableStateOf(false) }
    var lastAnalyzedTimestamp by remember { mutableStateOf(0L) }

    val classifier = remember { IngredientClassifier(context) }
    val executor = remember { java.util.concurrent.Executors.newSingleThreadExecutor() }
    val imageCapture = remember { androidx.camera.core.ImageCapture.Builder().build() }

    DisposableEffect(Unit) {
        onDispose {
            classifier.close()
            executor.shutdown()
        }
    }

    // --- Permissions ---
    var hasCamPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted -> hasCamPermission = granted }

    LaunchedEffect(Unit) {
        if (!hasCamPermission) permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    // ==========================================
    // NEW: GALLERY LAUNCHER
    // ==========================================
    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetMultipleContents() // <-- Tells Android to allow multiple selections
    ) { uris: List<Uri> -> // <-- Now receives a whole list of pictures!
        if (uris.isNotEmpty()) {
            isTakingPicture = true

            // For the background preview, we will just show the last picture they clicked
            capturedPhotoUri = uris.last()

            // Run the heavy AI math in the background so the app doesn't freeze
            scope.launch(Dispatchers.IO) {
                val allNewResults = mutableListOf<DetectionResult>()

                // Loop through EVERY picture they selected and scan it
                for (uri in uris) {
                    val results = classifier.classifyFromUri(uri)
                    allNewResults.addAll(results)
                }

                withContext(Dispatchers.Main) {
                    // Combine all new ingredients with any we already had locked
                    val combinedList = lockedResults + allNewResults

                    // Remove duplicates and keep up to 10 ingredients
                    lockedResults = combinedList.distinctBy { it.label }.take(10)

                    isCaptured = true
                    isTakingPicture = false
                }
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {

        // --- LIVE CAMERA PREVIEW ---
        if (!isCaptured && hasCamPermission) {
            androidx.compose.ui.viewinterop.AndroidView(
                factory = { ctx ->
                    val previewView = androidx.camera.view.PreviewView(ctx)
                    val cameraProviderFuture = androidx.camera.lifecycle.ProcessCameraProvider.getInstance(ctx)

                    cameraProviderFuture.addListener({
                        val cameraProvider = cameraProviderFuture.get()
                        val preview = androidx.camera.core.Preview.Builder().build().apply {
                            setSurfaceProvider(previewView.surfaceProvider)
                        }

                        val imageAnalysis = androidx.camera.core.ImageAnalysis.Builder()
                            .setBackpressureStrategy(androidx.camera.core.ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .setOutputImageFormat(androidx.camera.core.ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                            .build()

                        imageAnalysis.setAnalyzer(executor) { imageProxy ->
                            if (isTakingPicture || isCaptured) {
                                imageProxy.close()
                                return@setAnalyzer
                            }

                            val currentTime = System.currentTimeMillis()
                            if (currentTime - lastAnalyzedTimestamp >= 500) {
                                lastAnalyzedTimestamp = currentTime
                                val bitmap = imageProxy.toBitmap()
                                if (bitmap != null) {
                                    val results = classifier.classifyLiveFrame(bitmap)
                                    liveResults = results
                                }
                            }
                            imageProxy.close()
                        }

                        try {
                            cameraProvider.unbindAll()
                            cameraProvider.bindToLifecycle(
                                lifecycleOwner,
                                androidx.camera.core.CameraSelector.DEFAULT_BACK_CAMERA,
                                preview,
                                imageAnalysis,
                                imageCapture
                            )
                        } catch (e: Exception) {
                            android.util.Log.e("CameraX", "Binding failed", e)
                        }
                    }, ContextCompat.getMainExecutor(ctx))

                    previewView
                },
                modifier = Modifier.fillMaxSize()
            )
        }
        // --- SNAPPED/GALLERY PICTURE PREVIEW ---
        else if (isCaptured && capturedPhotoUri != null) {
            AsyncImage(
                model = capturedPhotoUri,
                contentDescription = "Captured Ingredient",
                modifier = Modifier.fillMaxSize(),
                contentScale = androidx.compose.ui.layout.ContentScale.Crop
            )
        }

        // --- Top Close Button ---
        Surface(
            onClick = { navController.popBackStack() },
            shape = RoundedCornerShape(50),
            color = Color.Black.copy(alpha = 0.5f),
            modifier = Modifier.padding(top = 48.dp, start = 16.dp).size(40.dp).align(Alignment.TopStart)
        ) {
            Box(contentAlignment = Alignment.Center) {
                Text("✕", color = Color.White, fontSize = 16.sp)
            }
        }

        // --- Bottom Sheet UI ---
        Box(modifier = Modifier.fillMaxWidth().align(Alignment.BottomCenter)) {
            Surface(
                color = Color(0xFF1A1A1A),
                shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 20.dp)) {
                    Box(modifier = Modifier.width(40.dp).height(4.dp).background(Color.White.copy(alpha = 0.3f), RoundedCornerShape(2.dp)).align(Alignment.CenterHorizontally))
                    Spacer(modifier = Modifier.height(16.dp))

                    val displayResults = if (isCaptured) lockedResults else liveResults

                    if (displayResults.isEmpty()) {
                        Text(if (isCaptured) "No ingredients found in picture." else "Point camera at ingredients...", color = Color.White.copy(alpha = 0.6f), fontSize = 15.sp)
                        Spacer(modifier = Modifier.height(20.dp))
                    } else {
                        Text(if (isCaptured) "Locked Ingredients" else "Live Detection", color = Color.White, fontSize = 18.sp, fontWeight = FontWeight.Bold)
                        Spacer(modifier = Modifier.height(14.dp))

                        displayResults.take(10).forEachIndexed { _, result ->
                            val confidence = (result.confidence * 100).toInt()
                            Row(
                                modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(text = result.label, color = Color.White, fontSize = 15.sp)
                                Surface(shape = RoundedCornerShape(20.dp), color = FriesYellow.copy(alpha = 0.2f)) {
                                    Text(
                                        text = "$confidence%",
                                        color = FriesYellow,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                                    )
                                }
                            }
                        }
                    }

                    Spacer(modifier = Modifier.height(16.dp))

                    // --- Action Buttons ---
                    if (!isCaptured) {
                        // LIVE MODE BUTTONS (Gallery & Snap)
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {

                            // 1. The New Gallery Button
                            Button(
                                onClick = { galleryLauncher.launch("image/*") },
                                enabled = !isTakingPicture,
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2A2A2A), contentColor = Color.White)
                            ) {
                                Text("Gallery", fontWeight = FontWeight.Bold)
                            }

                            // 2. The Snap Button
                            Button(
                                onClick = {
                                    isTakingPicture = true
                                    val photoFile = File.createTempFile("snap_", ".jpg", context.cacheDir)
                                    val outputOptions = androidx.camera.core.ImageCapture.OutputFileOptions.Builder(photoFile).build()

                                    imageCapture.takePicture(
                                        outputOptions,
                                        ContextCompat.getMainExecutor(context),
                                        object : androidx.camera.core.ImageCapture.OnImageSavedCallback {
                                            override fun onImageSaved(output: androidx.camera.core.ImageCapture.OutputFileResults) {
                                                capturedPhotoUri = Uri.fromFile(photoFile)

                                                // --- NEW ACCUMULATION LOGIC ---
                                                val combinedList = lockedResults + liveResults
                                                lockedResults = combinedList.distinctBy { it.label }

                                                isCaptured = true
                                                isTakingPicture = false
                                            }
                                            override fun onError(exc: androidx.camera.core.ImageCaptureException) {
                                                isTakingPicture = false
                                            }
                                        }
                                    )
                                },
                                enabled = !isTakingPicture,
                                modifier = Modifier.weight(2f),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(containerColor = FriesYellow, contentColor = Color.Black)
                            ) {
                                Text(if (isTakingPicture) "Processing..." else "Snap & Lock", fontWeight = FontWeight.Bold, color = Color.Black)
                            }
                        }
                    } else {
                        // SNAPPED MODE BUTTONS (Retake & Generate)
                        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
                            Button(
                                onClick = {
                                    // Clears the image preview state so the user can take another photo/gallery pick
                                    isCaptured = false
                                    capturedPhotoUri = null
                                },
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2A2A2A), contentColor = Color.White)
                            ) {
                                Text("Add More", fontWeight = FontWeight.Bold)
                            }

                            Button(
                                onClick = {
                                    val ingredientList = lockedResults.take(10).joinToString(",") { it.label }
                                    navController.navigate("recipe/$ingredientList")
                                },
                                enabled = lockedResults.isNotEmpty(),
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(containerColor = FriesYellow, contentColor = Color.Black)
                            ) {
                                Text("Generate Recipe", fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun RecipeScreen(navController: NavController, ingredientsRaw: String) {
    val context = LocalContext.current
    var isSaved by remember { mutableStateOf(false) }
    val ingredients = ingredientsRaw.split(",")
    var recipeText by remember { mutableStateOf("") }
    var isLoading by remember { mutableStateOf(true) }
    var errorMessage by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()
    val scrollState = rememberScrollState()

    LaunchedEffect(ingredients) {
        scope.launch(Dispatchers.IO) {
            try {
                val ingredientList = ingredients.joinToString(", ")
                val prompt = """
                    I have these ingredients: $ingredientList.
                    Suggest one simple recipe I can make.
                    Format your response as:
                    **Recipe Name**
                    
                    **Ingredients needed:**
                    - list each ingredient
                    
                    **Steps:**
                    1. step by step instructions
                    
                    **Tips:**
                    Any helpful cooking tips
                """.trimIndent()

                val response = callGroqApi(prompt)
                withContext(Dispatchers.Main) {
                    recipeText = response
                    isLoading = false
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    errorMessage = "Failed to generate recipe: ${e.message}"
                    isLoading = false
                }
            }
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF1A1A1A))
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 24.dp)
        ) {
            Spacer(modifier = Modifier.height(56.dp))

            Row(verticalAlignment = Alignment.CenterVertically) {
                Surface(
                    onClick = { navController.popBackStack() },
                    shape = RoundedCornerShape(50),
                    color = Color.White.copy(alpha = 0.1f),
                    modifier = Modifier.size(40.dp)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Text("←", color = Color.White, fontSize = 18.sp)
                    }
                }
                Spacer(modifier = Modifier.width(12.dp))
                Text(
                    "Recipe Suggestion",
                    color = Color.White,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold
                )
            }

            Spacer(modifier = Modifier.height(16.dp))

            androidx.compose.foundation.lazy.LazyRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                ingredients.forEach { ingredient ->
                    item {
                        Surface(
                            shape = RoundedCornerShape(20.dp),
                            color = FriesYellow.copy(alpha = 0.15f)
                        ) {
                            Text(
                                text = ingredient.trim(),
                                color = FriesYellow,
                                fontSize = 12.sp,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(24.dp))

            when {
                isLoading -> {
                    Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            androidx.compose.material3.CircularProgressIndicator(color = FriesYellow)
                            Spacer(modifier = Modifier.height(12.dp))
                            Text("Crafting your recipe...", color = Color.White.copy(alpha = 0.6f))
                        }
                    }
                }
                errorMessage != null -> {
                    Text(errorMessage!!, color = Color(0xFFFF7043))
                }
                else -> {
                    Column(modifier = Modifier.verticalScroll(scrollState)) {
                        Text(
                            text = recipeText,
                            color = Color.White,
                            fontSize = 15.sp,
                            lineHeight = 24.sp
                        )

                        Spacer(modifier = Modifier.height(16.dp))

                        Button(
                            onClick = {
                                RecipeStorage.saveRecipe(context, ingredientsRaw, recipeText)
                                isSaved = true
                            },
                            enabled = !isSaved,
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(14.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (isSaved) Color(0xFF2A2A2A) else FriesYellow,
                                contentColor = if (isSaved) Color.White else Color.Black
                            )
                        ) {
                            Text(
                                text = if (isSaved) "✓ Saved" else "Save Recipe",
                                fontWeight = FontWeight.Bold,
                                fontSize = 15.sp,
                                modifier = Modifier.padding(vertical = 4.dp)
                            )
                        }

                        Spacer(modifier = Modifier.height(32.dp))
                    }
                }
            }
        }
    }
}

@Composable
fun SavedRecipesScreen(navController: NavController) {
    val context = LocalContext.current
    var recipes by remember { mutableStateOf(RecipeStorage.getRecipes(context)) }
    val scrollState = rememberScrollState()

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF1A1A1A))
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 24.dp)
        ) {
            Spacer(modifier = Modifier.height(56.dp))

            Text(
                "Saved Recipes",
                color = Color.White,
                fontSize = 24.sp,
                fontWeight = FontWeight.Bold
            )

            Spacer(modifier = Modifier.height(20.dp))

            if (recipes.isEmpty()) {
                Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text("No saved recipes yet", color = Color.White.copy(alpha = 0.6f))
                        Text(
                            "Scan ingredients and save a recipe!",
                            color = Color.White.copy(alpha = 0.35f),
                            fontSize = 13.sp
                        )
                    }
                }
            } else {
                Column(modifier = Modifier.verticalScroll(scrollState)) {
                    recipes.forEach { recipe ->
                        SavedRecipeCard(
                            recipe = recipe,
                            onDelete = {
                                RecipeStorage.deleteRecipe(context, recipe.id)
                                recipes = RecipeStorage.getRecipes(context)
                            }
                        )
                    }
                    Spacer(modifier = Modifier.height(32.dp))
                }
            }
        }
    }
}

@Composable
fun SavedRecipeCard(recipe: SavedRecipe, onDelete: () -> Unit) {
    // State for expanding the recipe text
    var expanded by remember { mutableStateOf(false) }
    // State for showing the delete confirmation dialog
    var showDeleteDialog by remember { mutableStateOf(false) }

    // The Confirmation Dialog
    if (showDeleteDialog) {
        androidx.compose.material3.AlertDialog(
            onDismissRequest = { showDeleteDialog = false },
            title = {
                Text(
                    text = "Delete Recipe",
                    color = Color.White,
                    fontWeight = FontWeight.Bold
                )
            },
            text = {
                Text(
                    text = "Are you sure you want to delete this recipe? This action cannot be undone.",
                    color = Color.White.copy(alpha = 0.8f)
                )
            },
            confirmButton = {
                androidx.compose.material3.TextButton(
                    onClick = {
                        showDeleteDialog = false
                        onDelete() // Actually delete it now
                    }
                ) {
                    Text("Delete", color = Color(0xFFFF7043), fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                androidx.compose.material3.TextButton(
                    onClick = { showDeleteDialog = false }
                ) {
                    Text("Cancel", color = FriesYellow, fontWeight = FontWeight.Bold)
                }
            },
            containerColor = Color(0xFF2A2A2A), // Matches your app's dark theme
            shape = RoundedCornerShape(16.dp)
        )
    }

    Surface(
        onClick = { expanded = !expanded },
        shape = RoundedCornerShape(16.dp),
        color = Color(0xFF2A2A2A),
        modifier = Modifier
            .fillMaxWidth()
            .padding(bottom = 12.dp)
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            androidx.compose.foundation.lazy.LazyRow(
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                recipe.ingredients.split(",").forEach { ingredient ->
                    item {
                        Surface(
                            shape = RoundedCornerShape(20.dp),
                            color = FriesYellow.copy(alpha = 0.15f)
                        ) {
                            Text(
                                text = ingredient.trim(),
                                color = FriesYellow,
                                fontSize = 11.sp,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            Text(
                text = if (expanded) recipe.recipeText else recipe.recipeText.lines().take(3).joinToString("\n") + "...",
                color = Color.White.copy(alpha = 0.8f),
                fontSize = 13.sp,
                lineHeight = 20.sp
            )

            Spacer(modifier = Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = if (expanded) "Show less" else "Read more...",
                    color = FriesYellow,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold
                )

                Surface(
                    onClick = { showDeleteDialog = true }, // Opens the dialog instead of deleting instantly
                    shape = RoundedCornerShape(8.dp),
                    color = Color(0xFFFF7043).copy(alpha = 0.15f)
                ) {
                    Text(
                        "Delete",
                        color = Color(0xFFFF7043),
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }
        }
    }
}
suspend fun callGroqApi(prompt: String): String {
    val client = okhttp3.OkHttpClient.Builder()
        .connectTimeout(30, java.util.concurrent.TimeUnit.SECONDS)
        .readTimeout(60, java.util.concurrent.TimeUnit.SECONDS)
        .build()

    val json = JSONObject().apply {
        put("model", "llama-3.1-8b-instant")
        put("max_tokens", 1024)
        put("messages", JSONArray().apply {
            put(JSONObject().apply {
                put("role", "user")
                put("content", prompt)
            })
        })
    }

    val request = okhttp3.Request.Builder()
        .url("https://api.groq.com/openai/v1/chat/completions")
        .addHeader("Authorization", "Bearer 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")
        .addHeader("Content-Type", "application/json")
        .post(json.toString().toRequestBody("application/json".toMediaType()))
        .build()

    val response = client.newCall(request).execute()
    val responseString = response.body!!.string()
    android.util.Log.d("GroqAPI", responseString)

    val body = JSONObject(responseString)

    if (body.has("error")) {
        throw Exception(body.getJSONObject("error").getString("message"))
    }

    return body
        .getJSONArray("choices")
        .getJSONObject(0)
        .getJSONObject("message")
        .getString("content")
}


// A reusable UI component to make the steps look clean and uniform
@Composable
fun TutorialStep(icon: String, title: String, description: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.Top
    ) {
        Surface(
            shape = RoundedCornerShape(12.dp),
            color = FriesYellow.copy(alpha = 0.15f),
            modifier = Modifier.size(48.dp)
        ) {
            Box(contentAlignment = Alignment.Center) {
                Text(text = icon, fontSize = 24.sp)
            }
        }

        Spacer(modifier = Modifier.width(16.dp))

        Column {
            Text(
                text = title,
                color = Color.White,
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = description,
                color = Color.White.copy(alpha = 0.7f),
                fontSize = 14.sp,
                lineHeight = 20.sp
            )
        }
    }
}