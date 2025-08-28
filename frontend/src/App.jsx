import React, { useState, useRef } from 'react';
import {
  AppBar,
  Box,
  Button,
  Card,
  CardContent,
  Container,
  Grid,
  Typography,
  Toolbar,
  Avatar,
  Chip,
  Tab,
  Tabs,
  Paper,
  Alert,
  CircularProgress,
  Stack,
  Divider,
  IconButton,
  styled
} from '@mui/material';
import {
  CloudUpload,
  Assessment,
  RestartAlt,
  Image as ImageIcon,
  Timeline,
  CheckCircle,
  CompareArrows,
  Visibility,
  MedicalServices
} from '@mui/icons-material';
import { createTheme, ThemeProvider } from '@mui/material/styles';
import { LoadingButton } from '@mui/lab';

const API_BASE_URL = 'http://localhost:8000';

// Material Design theme with medical color palette
const theme = createTheme({
  palette: {
    primary: {
      main: '#1976d2', // Blue primary
      light: '#42a5f5',
      dark: '#1565c0',
    },
    secondary: {
      main: '#4caf50', // Green secondary
      light: '#81c784',
      dark: '#388e3c',
    },
    background: {
      default: '#f5f5f5',
      paper: '#ffffff',
    },
  },
  typography: {
    fontFamily: '"Roboto", "Helvetica", "Arial", sans-serif',
    h4: {
      fontWeight: 600,
    },
    h6: {
      fontWeight: 500,
    },
  },
  shape: {
    borderRadius: 8,
  },
  components: {
    MuiCard: {
      styleOverrides: {
        root: {
          boxShadow: '0 2px 8px rgba(0,0,0,0.12)',
        },
      },
    },
  },
});

// Styled components for upload areas
const UploadBox = styled(Paper)(({ theme, isDragActive }) => ({
  padding: theme.spacing(4),
  textAlign: 'center',
  border: `2px dashed ${isDragActive ? theme.palette.primary.main : theme.palette.grey[300]}`,
  backgroundColor: isDragActive ? theme.palette.primary.light + '0a' : 'transparent',
  cursor: 'pointer',
  transition: 'all 0.3s ease',
  '&:hover': {
    borderColor: theme.palette.primary.main,
    backgroundColor: theme.palette.primary.light + '05',
  },
}));

const ImageContainer = styled(Box)({
  minHeight: '400px',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  backgroundColor: '#fafafa',
  borderRadius: '8px',
  overflow: 'hidden',
});

function TabPanel({ children, value, index, ...other }) {
  return (
    <div role="tabpanel" hidden={value !== index} {...other}>
      {value === index && <Box>{children}</Box>}
    </div>
  );
}

function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [selectedGroundTruth, setSelectedGroundTruth] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState(0);
  
  const imageInputRef = useRef(null);
  const gtInputRef = useRef(null);

  const handleImageSelect = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedImage(file);
      setResults(null);
      setError(null);
    }
  };

  const handleGroundTruthSelect = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedGroundTruth(file);
    }
  };

  const handleSegmentation = async () => {
    if (!selectedImage) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('image', selectedImage);
    if (selectedGroundTruth) {
      formData.append('ground_truth', selectedGroundTruth);
    }

    try {
      const response = await fetch(`${API_BASE_URL}/upload/segment`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      
      if (data.success) {
        setResults(data);
        setActiveTab(0);
      } else {
        setError(data.error || 'Segmentation failed');
      }
    } catch (err) {
      setError('Network error: ' + err.message);
    } finally {
      setLoading(false);
    }
  };

  const resetAll = () => {
    setSelectedImage(null);
    setSelectedGroundTruth(null);
    setResults(null);
    setError(null);
    setActiveTab(0);
    if (imageInputRef.current) imageInputRef.current.value = '';
    if (gtInputRef.current) gtInputRef.current.value = '';
  };

  const handleTabChange = (event, newValue) => {
    setActiveTab(newValue);
  };

  const tabData = [
    { label: 'Original', icon: <ImageIcon />, key: 'original_image' },
    { label: 'Prediction', icon: <Timeline />, key: 'prediction_mask' },
    { label: 'Overlay', icon: <Visibility />, key: 'overlay_prediction' },
    ...(results?.ground_truth_mask ? [{ label: 'Ground Truth', icon: <CheckCircle />, key: 'ground_truth_mask' }] : []),
    ...(results?.comparison_overlay ? [{ label: 'Comparison', icon: <CompareArrows />, key: 'comparison_overlay' }] : [])
  ];

  return (
    <ThemeProvider theme={theme}>
      <Box sx={{ flexGrow: 1, minHeight: '100vh', backgroundColor: 'background.default' }}>
        {/* App Bar */}
        <AppBar position="static" elevation={2}>
          <Toolbar>
            <Avatar sx={{ mr: 2, bgcolor: 'primary.dark' }}>
              <MedicalServices />
            </Avatar>
            <Box sx={{ flexGrow: 1 }}>
              <Typography variant="h6" component="div">
                MISO
              </Typography>
              <Typography variant="caption" color="inherit" sx={{ opacity: 0.8 }}>
                Medical Image Segmentation for Organoids
              </Typography>
            </Box>
            <Button
              color="inherit"
              startIcon={<RestartAlt />}
              onClick={resetAll}
              variant="outlined"
              sx={{ borderColor: 'rgba(255,255,255,0.3)', color: 'white' }}
            >
              Reset
            </Button>
          </Toolbar>
        </AppBar>

        <Container maxWidth="xl" sx={{ py: 4 }}>
          <Grid container spacing={4}>
            {/* Upload Section */}
            <Grid item xs={12} md={4}>
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <CloudUpload color="primary" />
                    Upload Images
                  </Typography>
                  
                  {/* Main Image Upload */}
                  <Box sx={{ mb: 3 }}>
                    <Typography variant="subtitle2" color="text.secondary" sx={{ mb: 1 }}>
                      Medical Image *
                    </Typography>
                    <input
                      ref={imageInputRef}
                      type="file"
                      accept="image/*"
                      onChange={handleImageSelect}
                      style={{ display: 'none' }}
                      id="image-upload"
                    />
                    <label htmlFor="image-upload">
                      <UploadBox component="div">
                        <CloudUpload sx={{ fontSize: 48, color: 'primary.main', mb: 1 }} />
                        <Typography variant="body2" color="text.secondary">
                          {selectedImage ? selectedImage.name : 'Click to upload medical image'}
                        </Typography>
                        <Typography variant="caption" color="text.secondary">
                          Supports JPG, PNG, TIFF formats
                        </Typography>
                      </UploadBox>
                    </label>
                  </Box>

                  {/* Ground Truth Upload */}
                  <Box sx={{ mb: 3 }}>
                    <Typography variant="subtitle2" color="text.secondary" sx={{ mb: 1 }}>
                      Ground Truth (Optional)
                    </Typography>
                    <input
                      ref={gtInputRef}
                      type="file"
                      accept="image/*"
                      onChange={handleGroundTruthSelect}
                      style={{ display: 'none' }}
                      id="gt-upload"
                    />
                    <label htmlFor="gt-upload">
                      <UploadBox component="div" sx={{ py: 2 }}>
                        <CheckCircle sx={{ fontSize: 24, color: 'secondary.main', mb: 0.5 }} />
                        <Typography variant="caption" color="text.secondary">
                          {selectedGroundTruth ? selectedGroundTruth.name : 'Upload ground truth mask'}
                        </Typography>
                      </UploadBox>
                    </label>
                  </Box>

                  {/* Segment Button */}
                  <LoadingButton
                    fullWidth
                    variant="contained"
                    size="large"
                    loading={loading}
                    disabled={!selectedImage}
                    onClick={handleSegmentation}
                    startIcon={<Assessment />}
                    loadingPosition="start"
                    sx={{ py: 1.5 }}
                  >
                    {loading ? 'Processing...' : 'Segment Image'}
                  </LoadingButton>

                  {/* Error Display */}
                  {error && (
                    <Alert severity="error" sx={{ mt: 2 }}>
                      {error}
                    </Alert>
                  )}
                </CardContent>
              </Card>
            </Grid>

            {/* Results Section */}
            <Grid item xs={12} md={8}>
              {results ? (
                <Card>
                  {/* Tabs */}
                  <Box sx={{ borderBottom: 1, borderColor: 'divider' }}>
                    <Tabs 
                      value={activeTab} 
                      onChange={handleTabChange}
                      variant="scrollable"
                      scrollButtons="auto"
                    >
                      {tabData.map((tab, index) => (
                        <Tab
                          key={index}
                          icon={tab.icon}
                          label={tab.label}
                          iconPosition="start"
                          sx={{ minHeight: 64 }}
                        />
                      ))}
                    </Tabs>
                  </Box>

                  {/* Image Display */}
                  <CardContent>
                    {tabData.map((tab, index) => (
                      <TabPanel key={index} value={activeTab} index={index}>
                        <ImageContainer>
                          <img
                            src={results[tab.key]}
                            alt={tab.label}
                            style={{
                              maxWidth: '100%',
                              maxHeight: '400px',
                              objectFit: 'contain'
                            }}
                          />
                        </ImageContainer>
                      </TabPanel>
                    ))}
                  </CardContent>

                  {/* Metrics */}
                  {results.metrics && (
                    <>
                      <Divider />
                      <CardContent>
                        <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                          <Assessment color="primary" />
                          Segmentation Metrics
                        </Typography>
                        <Grid container spacing={3} sx={{ mt: 1 }}>
                          <Grid item xs={12} sm={6}>
                            <Card variant="outlined" sx={{ bgcolor: 'secondary.dark', color: 'white' }}>
                              <CardContent sx={{ textAlign: 'center' }}>
                                <Stack direction="row" alignItems="center" justifyContent="center" spacing={1} sx={{ mb: 1 }}>
                                  <Avatar sx={{ bgcolor: 'secondary.main', width: 32, height: 32 }}>
                                    <Typography variant="caption" fontWeight="bold">IoU</Typography>
                                  </Avatar>
                                  <Box>
                                    <Typography variant="body2" color="white">
                                      Intersection over Union
                                    </Typography>
                                    <Typography variant="h5" fontWeight="bold" color="white">
                                      {(results.metrics.iou * 100).toFixed(2)}%
                                    </Typography>
                                  </Box>
                                </Stack>
                              </CardContent>
                            </Card>
                          </Grid>
                          <Grid item xs={12} sm={6}>
                            <Card variant="outlined" sx={{ bgcolor: 'primary.dark', color: 'white' }}>
                              <CardContent sx={{ textAlign: 'center' }}>
                                <Stack direction="row" alignItems="center" justifyContent="center" spacing={1} sx={{ mb: 1 }}>
                                  <Avatar sx={{ bgcolor: 'primary.main', width: 32, height: 32 }}>
                                    <Typography variant="caption" fontWeight="bold">DSC</Typography>
                                  </Avatar>
                                  <Box>
                                    <Typography variant="body2" color="white">
                                      Dice Score Coefficient
                                    </Typography>
                                    <Typography variant="h5" fontWeight="bold" color="white">
                                      {(results.metrics.dice * 100).toFixed(2)}%
                                    </Typography>
                                  </Box>
                                </Stack>
                              </CardContent>
                            </Card>
                          </Grid>
                        </Grid>
                      </CardContent>
                    </>
                  )}
                </Card>
              ) : (
                <Card>
                  <CardContent sx={{ textAlign: 'center', py: 8 }}>
                    <Assessment sx={{ fontSize: 80, color: 'text.secondary', mb: 2 }} />
                    <Typography variant="h5" color="text.secondary" gutterBottom>
                      No results yet
                    </Typography>
                    <Typography variant="body1" color="text.secondary">
                      Upload a medical image and click "Segment Image" to see AI-powered segmentation results
                    </Typography>
                  </CardContent>
                </Card>
              )}
            </Grid>
          </Grid>
        </Container>
      </Box>
    </ThemeProvider>
  );
}

export default App;