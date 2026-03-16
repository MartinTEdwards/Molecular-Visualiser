package com.visualizer;

import javafx.animation.AnimationTimer;
import javafx.application.Application;
import javafx.application.Platform;
import javafx.scene.Scene;
import javafx.scene.control.Menu;
import javafx.scene.control.MenuBar;
import javafx.scene.control.MenuItem;
import javafx.scene.image.ImageView;
import javafx.scene.image.PixelBuffer;
import javafx.scene.image.PixelFormat;
import javafx.scene.image.WritableImage;
import javafx.scene.layout.BorderPane;
import javafx.stage.FileChooser;
import javafx.stage.Stage;

import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.BufferUtils;
import org.lwjgl.glfw.GLFWErrorCallback;
import org.lwjgl.opengl.GL;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.lwjgl.glfw.GLFW.*;
import static org.lwjgl.opengl.GL33.*;
import static org.lwjgl.system.MemoryUtil.NULL;

/**
 * High-Performance Molecular Visualization Application
 * Blueprint implementation utilizing JavaFX, LWJGL 3, JOML, and Impostor Shaders.
 */
public class MolecularVisualizer extends Application {

    // --- Phase 2: Core Data Structures ---
    
    public static class Atom {
        public float x, y, z;
        public String element;
        public float radius;
        public Vector3f color;
        public int atomId;

        public Atom(int id, float x, float y, float z, String el, float r, Vector3f c) {
            this.atomId = id; this.x = x; this.y = y; this.z = z;
            this.element = el; this.radius = r; this.color = c;
        }
    }

    public static class Bond {
        public Atom a, b;
        public float length;

        public Bond(Atom a, Atom b) {
            this.a = a; this.b = b;
            this.length = new Vector3f(a.x, a.y, a.z).distance(new Vector3f(b.x, b.y, b.z));
        }
    }

    public static class MolecularGraph {
        public List<Atom> atoms = new ArrayList<>();
        public List<Bond> bonds = new ArrayList<>();
        
        public void clear() {
            atoms.clear();
            bonds.clear();
        }
    }

    // --- Phase 3: Parsing and Spatial Hashing Subsystem ---

    public static class SpatialHashGrid {
        private final float cellSize = 2.5f;
        private final Map<Integer, List<Atom>> grid = new HashMap<>();

        private int hash(float x, float y, float z) {
            int hx = (int) Math.floor(x / cellSize);
            int hy = (int) Math.floor(y / cellSize);
            int hz = (int) Math.floor(z / cellSize);
            // Prime number XOR multiplication formula for spatial hashing
            return (hx * 73856093) ^ (hy * 19349663) ^ (hz * 83492791);
        }

        public void buildGrid(List<Atom> atoms) {
            grid.clear();
            for (Atom atom : atoms) {
                int key = hash(atom.x, atom.y, atom.z);
                grid.computeIfAbsent(key, k -> new ArrayList<>()).add(atom);
            }
        }

        public void perceiveBonds(MolecularGraph graph) {
            graph.bonds.clear();
            for (int i = 0; i < graph.atoms.size(); i++) {
                Atom a = graph.atoms.get(i);
                int hx = (int) Math.floor(a.x / cellSize);
                int hy = (int) Math.floor(a.y / cellSize);
                int hz = (int) Math.floor(a.z / cellSize);

                // Check 27 surrounding cells (including self)
                for (int dx = -1; dx <= 1; dx++) {
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dz = -1; dz <= 1; dz++) {
                            int key = ((hx + dx) * 73856093) ^ ((hy + dy) * 19349663) ^ ((hz + dz) * 83492791);
                            List<Atom> cellAtoms = grid.getOrDefault(key, Collections.emptyList());
                            
                            for (Atom b : cellAtoms) {
                                if (a.atomId >= b.atomId) continue; // Prevent double-counting and self-bonding
                                
                                float dist = new Vector3f(a.x, a.y, a.z).distance(new Vector3f(b.x, b.y, b.z));
                                if (dist < (a.radius + b.radius + 0.4f)) {
                                    graph.bonds.add(new Bond(a, b));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    public static class LegacyPDBParser {
        public static void parse(File file, MolecularGraph graph) throws IOException {
            graph.clear();
            BufferedReader br = new BufferedReader(new FileReader(file));
            String line;
            int idCounter = 0;
            
            while ((line = br.readLine()) != null) {
                if (line.startsWith("ATOM  ") || line.startsWith("HETATM")) {
                    try {
                        float x = Float.parseFloat(line.substring(30, 38).trim());
                        float y = Float.parseFloat(line.substring(38, 46).trim());
                        float z = Float.parseFloat(line.substring(46, 54).trim());
                        
                        String element = line.length() >= 78 ? line.substring(76, 78).trim() : "C";
                        if (element.isEmpty()) element = "C";
                        
                        // Basic covalent radii mapping
                        float radius = element.equalsIgnoreCase("H") ? 0.32f : 
                                       element.equalsIgnoreCase("O") ? 0.73f : 
                                       element.equalsIgnoreCase("N") ? 0.75f : 0.77f; // Default to C
                                       
                        // Basic CPK color mapping
                        Vector3f color = element.equalsIgnoreCase("H") ? new Vector3f(1.0f, 1.0f, 1.0f) :
                                         element.equalsIgnoreCase("O") ? new Vector3f(1.0f, 0.0f, 0.0f) :
                                         element.equalsIgnoreCase("N") ? new Vector3f(0.0f, 0.0f, 1.0f) :
                                         new Vector3f(0.5f, 0.5f, 0.5f); // Default to Grey (C)

                        graph.atoms.add(new Atom(idCounter++, x, y, z, element, radius, color));
                    } catch (NumberFormatException | StringIndexOutOfBoundsException ignored) {}
                }
            }
            br.close();
            
            SpatialHashGrid hashGrid = new SpatialHashGrid();
            hashGrid.buildGrid(graph.atoms);
            hashGrid.perceiveBonds(graph);
            System.out.println("Loaded " + graph.atoms.size() + " atoms and perceived " + graph.bonds.size() + " bonds.");
        }
    }

    // --- Phase 4 & 5: Rendering Bridge and GPU Shaders ---
    
    // Shader Strings embedded for encapsulation
    private static final String SPHERE_VERT = 
        "#version 330 core\n" +
        "layout (location = 0) in vec2 quadCoord;\n" +
        "layout (location = 1) in vec3 instancePos;\n" +
        "layout (location = 2) in float instanceRadius;\n" +
        "layout (location = 3) in vec3 instanceColor;\n" +
        "uniform mat4 projection;\n" +
        "uniform mat4 view;\n" +
        "out vec2 mapping;\n" +
        "out vec3 color;\n" +
        "out float radius;\n" +
        "out vec3 viewPos;\n" +
        "void main() {\n" +
        "    mapping = quadCoord;\n" +
        "    color = instanceColor;\n" +
        "    radius = instanceRadius;\n" +
        "    vec4 vPos = view * vec4(instancePos, 1.0);\n" +
        "    viewPos = vPos.xyz;\n" +
        "    vPos.xy += quadCoord * instanceRadius;\n" +
        "    gl_Position = projection * vPos;\n" +
        "}";

    private static final String SPHERE_FRAG = 
        "#version 330 core\n" +
        "in vec2 mapping;\n" +
        "in vec3 color;\n" +
        "in float radius;\n" +
        "in vec3 viewPos;\n" +
        "out vec4 FragColor;\n" +
        "uniform mat4 projection;\n" +
        "uniform vec3 lightDir;\n" +
        "void main() {\n" +
        "    float d = dot(mapping, mapping);\n" +
        "    if (d > 1.0) discard;\n" +
        "    float z = sqrt(1.0 - d);\n" +
        "    vec3 normal = vec3(mapping.x, mapping.y, z);\n" +
        "    vec3 lDir = normalize(lightDir);\n" +
        "    float diff = max(dot(normal, lDir), 0.0);\n" +
        "    vec3 viewDir = vec3(0.0, 0.0, 1.0);\n" +
        "    vec3 halfDir = normalize(lDir + viewDir);\n" +
        "    float spec = pow(max(dot(normal, halfDir), 0.0), 32.0);\n" +
        "    vec3 finalColor = color * (diff * 0.8 + 0.2) + vec3(1.0) * spec * 0.5;\n" +
        "    FragColor = vec4(finalColor, 1.0);\n" +
        "    vec4 clipPos = projection * vec4(viewPos + normal * radius, 1.0);\n" +
        "    gl_FragDepth = (clipPos.z / clipPos.w) * 0.5 + 0.5;\n" +
        "}";

    private final AtomicBoolean running = new AtomicBoolean(true);
    private final MolecularGraph currentGraph = new MolecularGraph();
    private volatile boolean dataUpdated = false;

    private int renderWidth = 1024;
    private int renderHeight = 768;
    private PixelBuffer<ByteBuffer> pixelBuffer;
    private WritableImage fxImage;
    private ImageView imageView;
    private ByteBuffer nioPixelBuffer;
    
    // Camera state
    private float cameraZ = -50.0f;
    private float rotationX = 0.0f, rotationY = 0.0f;

    @Override
    public void start(Stage primaryStage) {
        BorderPane root = new BorderPane();
        
        MenuBar menuBar = new MenuBar();
        Menu fileMenu = new Menu("File");
        MenuItem openItem = new MenuItem("Open PDB...");
        openItem.setOnAction(e -> {
            FileChooser chooser = new FileChooser();
            File file = chooser.showOpenDialog(primaryStage);
            if (file != null) {
                try {
                    LegacyPDBParser.parse(file, currentGraph);
                    dataUpdated = true;
                } catch (IOException ex) {
                    ex.printStackTrace();
                }
            }
        });
        fileMenu.getItems().add(openItem);
        menuBar.getMenus().add(fileMenu);
        root.setTop(menuBar);

        // Initialize zero-copy bridge buffers
        nioPixelBuffer = BufferUtils.createByteBuffer(renderWidth * renderHeight * 4);
        PixelFormat<ByteBuffer> format = PixelFormat.getByteBgraPreInstance();
        pixelBuffer = new PixelBuffer<>(renderWidth, renderHeight, nioPixelBuffer, format);
        fxImage = new WritableImage(pixelBuffer);
        
        imageView = new ImageView(fxImage);
        root.setCenter(imageView);

        // UI Interactions for Camera
        imageView.setOnMouseDragged(e -> {
            rotationY += e.getSceneX() * 0.005f;
            rotationX += e.getSceneY() * 0.005f;
        });
        imageView.setOnScroll(e -> cameraZ += (float) e.getDeltaY() * 0.1f);

        Scene scene = new Scene(root, renderWidth, renderHeight);
        primaryStage.setTitle("High-Performance Molecular Visualizer");
        primaryStage.setScene(scene);
        primaryStage.setOnCloseRequest(e -> running.set(false));
        primaryStage.show();

        // Start JavaFX AnimationTimer for Buffer Updates
        new AnimationTimer() {
            @Override
            public void handle(long now) {
                // Signals JavaFX to redraw from the updated native NIO buffer
                pixelBuffer.updateBuffer(pb -> null); 
            }
        }.start();

        // Instantiate and Start the Dedicated LWJGL RenderLoop Thread
        Thread renderThread = new Thread(this::runRenderLoop, "LWJGL-Render-Thread");
        renderThread.setDaemon(true);
        renderThread.start();
        
        // Load default mock data to show immediately
        loadMockData();
    }
    
    private void loadMockData() {
        currentGraph.clear();
        currentGraph.atoms.add(new Atom(0, 0, 0, 0, "O", 0.73f, new Vector3f(1.0f, 0.0f, 0.0f)));
        currentGraph.atoms.add(new Atom(1, 1.2f, 1.0f, 0, "H", 0.32f, new Vector3f(1.0f, 1.0f, 1.0f)));
        currentGraph.atoms.add(new Atom(2, -1.2f, 1.0f, 0, "H", 0.32f, new Vector3f(1.0f, 1.0f, 1.0f)));
        SpatialHashGrid grid = new SpatialHashGrid();
        grid.buildGrid(currentGraph.atoms);
        grid.perceiveBonds(currentGraph);
        dataUpdated = true;
    }

    private int compileShader(int type, String source) {
        int shader = glCreateShader(type);
        glShaderSource(shader, source);
        glCompileShader(shader);
        if (glGetShaderi(shader, GL_COMPILE_STATUS) == 0) {
            System.err.println("Shader Compilation Failed: " + glGetShaderInfoLog(shader));
        }
        return shader;
    }

    private void runRenderLoop() {
        GLFWErrorCallback.createPrint(System.err).set();
        if (!glfwInit()) throw new IllegalStateException("Unable to initialize GLFW");

        // Request Headless/Invisible Window just to get an OpenGL context
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

        long window = glfwCreateWindow(renderWidth, renderHeight, "Hidden", NULL, NULL);
        if (window == NULL) throw new RuntimeException("Failed to create GLFW context");

        glfwMakeContextCurrent(window);
        GL.createCapabilities();

        // Setup FBO Manager
        int fbo = glGenFramebuffers();
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);

        int colorTex = glGenTextures();
        glBindTexture(GL_TEXTURE_2D, colorTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, renderWidth, renderHeight, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorTex, 0);

        int depthRbo = glGenRenderbuffers();
        glBindRenderbuffer(GL_RENDERBUFFER, depthRbo);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, renderWidth, renderHeight);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depthRbo);

        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            throw new RuntimeException("FBO is incomplete!");
        }

        // Setup Pipeline
        int shaderProgram = glCreateProgram();
        int vShader = compileShader(GL_VERTEX_SHADER, SPHERE_VERT);
        int fShader = compileShader(GL_FRAGMENT_SHADER, SPHERE_FRAG);
        glAttachShader(shaderProgram, vShader);
        glAttachShader(shaderProgram, fShader);
        glLinkProgram(shaderProgram);
        glUseProgram(shaderProgram);

        int projLoc = glGetUniformLocation(shaderProgram, "projection");
        int viewLoc = glGetUniformLocation(shaderProgram, "view");
        int lightLoc = glGetUniformLocation(shaderProgram, "lightDir");

        glUniform3f(lightLoc, 1.0f, 1.0f, 1.0f); // Directional light

        // Base Quad VBO for impostors spanning [-1, -1] to [1, 1]
        float[] quadVertices = {
            -1.0f, -1.0f,  1.0f, -1.0f,  -1.0f,  1.0f,  1.0f,  1.0f
        };
        int vao = glGenVertexArrays();
        glBindVertexArray(vao);

        int quadVbo = glGenBuffers();
        glBindBuffer(GL_ARRAY_BUFFER, quadVbo);
        glBufferData(GL_ARRAY_BUFFER, quadVertices, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, false, 0, 0);

        int instanceVbo = glGenBuffers();
        glBindBuffer(GL_ARRAY_BUFFER, instanceVbo);
        // pos(3) + radius(1) + color(3) = 7 floats per instance
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, false, 7 * Float.BYTES, 0);
        glVertexAttribDivisor(1, 1);
        
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 1, GL_FLOAT, false, 7 * Float.BYTES, 3 * Float.BYTES);
        glVertexAttribDivisor(2, 1);
        
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 3, GL_FLOAT, false, 7 * Float.BYTES, 4 * Float.BYTES);
        glVertexAttribDivisor(3, 1);

        glEnable(GL_DEPTH_TEST);
        glClearColor(0.1f, 0.1f, 0.15f, 1.0f);

        Matrix4f projMatrix = new Matrix4f().perspective((float) Math.toRadians(45.0f), 
                                                (float) renderWidth / renderHeight, 0.1f, 1000.0f);
        FloatBuffer matrixBuffer = BufferUtils.createFloatBuffer(16);
        
        int atomCount = 0;

        while (running.get() && !glfwWindowShouldClose(window)) {
            // Update VBO if data changed
            if (dataUpdated) {
                synchronized(currentGraph) {
                    atomCount = currentGraph.atoms.size();
                    FloatBuffer instanceData = BufferUtils.createFloatBuffer(atomCount * 7);
                    for (Atom a : currentGraph.atoms) {
                        instanceData.put(a.x).put(a.y).put(a.z);
                        instanceData.put(a.radius);
                        instanceData.put(a.color.x).put(a.color.y).put(a.color.z);
                    }
                    instanceData.flip();
                    glBindBuffer(GL_ARRAY_BUFFER, instanceVbo);
                    glBufferData(GL_ARRAY_BUFFER, instanceData, GL_DYNAMIC_DRAW);
                }
                dataUpdated = false;
            }

            // Render Frame
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glViewport(0, 0, renderWidth, renderHeight);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            glUseProgram(shaderProgram);
            glUniformMatrix4fv(projLoc, false, projMatrix.get(matrixBuffer));

            Matrix4f viewMatrix = new Matrix4f()
                    .translate(0, 0, cameraZ)
                    .rotateX(rotationX)
                    .rotateY(rotationY);
            glUniformMatrix4fv(viewLoc, false, viewMatrix.get(matrixBuffer));

            glBindVertexArray(vao);
            // Dispatch single instanced draw call
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, atomCount);

            // Read pixels directly into NIO buffer for JavaFX
            nioPixelBuffer.clear();
            glReadPixels(0, 0, renderWidth, renderHeight, GL_BGRA, GL_UNSIGNED_BYTE, nioPixelBuffer);

            // Throttle to save CPU/GPU cycles (approx 60 FPS)
            try { Thread.sleep(16); } catch (InterruptedException e) { break; }
        }

        glfwDestroyWindow(window);
        glfwTerminate();
    }

    public static void main(String[] args) {
        launch(args);
    }
}