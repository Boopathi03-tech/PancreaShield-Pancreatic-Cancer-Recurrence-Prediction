const express = require('express');
const { createProxyMiddleware } = require('http-proxy-middleware');
const app = express();

// Proxy all requests to Flask
app.use('/', createProxyMiddleware({ 
  target: 'http://localhost:5000',
  changeOrigin: true 
}));

app.listen(3000, () => {
  console.log('Node proxy running on http://localhost:3000');
});