# PDP Plotter Frontend

An interactive Angular web application for visualizing Partial Dependence Plots (PDPs) from Gaussian Process Regression models. This frontend provides an intuitive interface for exploring machine learning model predictions and understanding feature dependencies in real-time.

## 🚀 Features

### 📊 **Interactive PDP Visualization**
- **Multi-Model Comparison**: Load and compare PDPs from multiple GPR models simultaneously
- **Real-time Updates**: Dynamic plot regeneration when adjusting feature values

### 🎛️ **Feature Control Interface**
- **Interactive Sliders**: Intuitive slider controls for each model feature
- **Precise Text Input**: Direct numerical input with real-time validation
- **Feature Range Display**: Visual indicators showing valid feature ranges
- **Synchronized Controls**: All controls update simultaneously across the interface

### 📈 **Advanced Plot Features**
- **Current Point Visualization**: Red markers showing current prediction points on each PDP
- **Feature Range Indicators**: Dashed vertical lines displaying min/max training ranges
- **Out-of-Range Detection**: Automatic graying of plots when features exceed training bounds
- **Uncertainty Bands**: Toggle-able standard deviation visualization for model confidence
- **Training Data Overlay**: Display original training data points for context

### 🔧 **State Management**
- **Zoom Persistence**: Maintains zoom and pan levels across plot updates
- **Legend Visibility**: Preserves show/hide states for legend items during slider changes
- **Synchronized Y-Axes**: Consistent scaling across all feature subplots
- **Session State**: Maintains user preferences throughout the session

### 🎨 **User Experience**
- **Bootstrap 5 UI**: Clean, responsive interface with professional styling
- **Color-Coded Models**: Distinct color schemes for easy model identification
- **Interactive Legend**: Click legend items to toggle trace visibility
- **Toast Notifications**: User feedback for loading states and errors
- **FontAwesome Icons**: Intuitive iconography throughout the interface

## 🏗️ Architecture

The frontend follows Angular's feature-based architecture with clear separation of concerns:

```
src/app/
├── features/                    # Feature modules
│   ├── model-list/             # Model selection and loading
│   └── pdp-plotter/            # Main PDP visualization
│       ├── feature-slider-textbox/  # Feature controls
│       ├── model-info/         # Model information display
│       └── plot/               # Core plotting component
├── services/                   # Shared services
│   ├── model.ts               # Model management API calls
│   ├── pdp-plotter.ts         # PDP data fetching
│   └── data-sharing.ts        # State management
├── shared/                    # Shared components
└── environments/              # Environment configurations
```

## 🛠️ Technology Stack

- **Angular 20**: Latest Angular framework with standalone components
- **TypeScript 5.8**: Type-safe development with modern language features
- **Plotly.js 3.0**: High-performance interactive plotting library
- **Bootstrap 5.3**: Responsive UI framework with utilities
- **RxJS 7.8**: Reactive programming for data flow management
- **NgX-Toastr**: Toast notification system
- **FontAwesome**: Icon library for UI elements

## 📁 Key Components

### `features/pdp-plotter/pdp-plotter.ts`
Main orchestrator component that:
- Manages overall application state
- Coordinates between child components
- Handles model loading and validation
- Controls plot regeneration logic

### `features/pdp-plotter/plot/plot.ts`
Core visualization engine that:
- Integrates with Plotly.js for rendering
- Manages plot data preparation and formatting
- Implements state preservation (zoom, legend visibility)
- Handles feature range validation and out-of-range detection
- Creates multiple trace types (PDP lines, uncertainty bands, training data, current points)

### `features/pdp-plotter/feature-slider-textbox/`
Interactive control components that:
- Provide dual input methods (slider + text)
- Implement real-time validation
- Sync values across input types
- Emit changes to parent components

### `services/model.ts`
Model management service that:
- Communicates with backend API endpoints
- Handles model loading and unloading
- Manages model compatibility validation
- Retrieves feature information and ranges

### `services/pdp-plotter.ts`
Plot data service that:
- Fetches PDP calculations from backend
- Handles feature value submissions
- Manages API communication for plot generation

### `services/data-sharing.ts`
Centralized state management that:
- Maintains current feature values
- Manages loaded model information
- Provides reactive data streams
- Coordinates component communication

## 🔧 Configuration

### Environment Variables
The application uses Angular's environment system for configuration:

**Development (`src/environments/environment.ts`)**:
```typescript
export const environment = {
  production: false,
  apiBaseUrl: 'http://localhost:8000/api/v1'
};
```

**Production (`src/environments/environment.prod.ts`)**:
```typescript
export const environment = {
  production: true,
  apiBaseUrl: '/api/v1'  // Relative URL for Nginx proxy
};
```

### Proxy Configuration
For development, the application includes proxy configuration (`proxy.conf.json`) to handle CORS and backend communication.

## 🚀 Getting Started

### Prerequisites
- Node.js 18+ and npm
- Angular CLI 20+

### Development Setup
```bash
# Install dependencies
npm install

# Start development server
npm start
# or
ng serve

# Navigate to http://localhost:4200
```

### Build for Production
### Docker Deployment
```bash
# Push to registry 
```
## 🔗 API Integration

The frontend communicates with the FastAPI backend through the following endpoints:

### Model Management
- `GET /api/v1/models/available` - List available model files
- `POST /api/v1/models/load-multiple` - Load selected models
- `GET /api/v1/models/loaded` - Get currently loaded models
- `GET /api/v1/models/features/{modelId}` - Get model feature information
- `DELETE /api/v1/models/unload` - Unload models from memory

### Plot Generation
- `POST /api/v1/plotter/features` - Generate PDP data for current feature values

## 📊 Plot Features in Detail

### Partial Dependence Plots
- **Purpose**: Show how model predictions change with individual feature variations
- **Visualization**: Smooth lines showing prediction trends across feature ranges
- **Multi-Model**: Compare how different models respond to the same feature changes

### Uncertainty Visualization
- **Standard Deviation Bands**: Semi-transparent areas showing model confidence
- **Toggle Control**: Users can show/hide uncertainty visualization
- **Color Coding**: Matches model colors with transparency

### Current Point Indicators
- **Real-Time Updates**: Red markers showing current slider positions
- **Interpolated Values**: Precise predictions at current feature values
- **Visual Feedback**: Immediate response to feature value changes

### Training Data Overlay
- **Observed Points**: Small dots showing original training data
- **Context Provision**: Helps users understand data density and coverage
- **Model Comparison**: Shows how different models were trained

### Feature Range Validation
- **Range Indicators**: Dashed vertical lines at training data boundaries
- **Out-of-Range Detection**: Automatic graying when features exceed valid ranges
- **Per-Model Validation**: Each model can have different valid ranges

## 🎯 User Workflow

1. **Model Selection**: Choose and load one or more GPR models from available files
2. **Feature Exploration**: Adjust feature values using sliders or text inputs
3. **Visual Analysis**: 
   - Observe PDP changes across different models
   - Toggle uncertainty bands and training data
   - Zoom into specific regions of interest
   - Compare model behaviors and confidence levels
4. **Range Awareness**: Monitor feature range validity with visual indicators
5. **State Persistence**: Maintain zoom levels and visibility preferences during exploration

## 🔍 Advanced Features

### State Preservation System
The application implements sophisticated state preservation:
- **Zoom States**: Maintains zoom and pan levels when regenerating plots
- **Legend Visibility**: Remembers which traces are hidden/shown
- **Synchronized Updates**: Preserves user preferences across feature changes

### Responsive Design
- **Adaptive Layout**: Optimized for desktop and tablet viewing
- **Dynamic Sizing**: Plot components resize based on available space
- **Mobile Compatibility**: Touch-friendly controls and interactions

### Performance Optimization
- **Efficient Rendering**: Optimized Plotly.js configuration for smooth interactions
- **Data Caching**: Intelligent data management to minimize API calls
- **Reactive Updates**: RxJS-powered reactive data flow for responsive UI


## 🔧 Development Tools

### Code Quality
- **TypeScript**: Full type safety with strict mode enabled
- **Angular Linting**: ESLint configuration for code consistency
- **Prettier**: Code formatting for consistent style

### Testing
```bash
# Run unit tests
ng test

# Run end-to-end tests
ng e2e
```

### Build Analysis
```bash
# Analyze bundle size
ng build --stats-json
npx webpack-bundle-analyzer dist/stats.json
```

## 🐳 Docker Configuration

The application includes a multi-stage Dockerfile optimized for production:

1. **Build Stage**: Compiles Angular application
2. **Production Stage**: Serves with Nginx
3. **Configuration**: Includes custom Nginx config for SPA routing

## 📄 License

This project is part of the H175 fuel cell modeling framework developed by H2FLY GmbH.