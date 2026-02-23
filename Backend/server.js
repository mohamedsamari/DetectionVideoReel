const express = require('express');
const multer = require('multer');
const axios = require("axios");
const cors = require('cors');
const { exec } = require('child_process');
const fs = require('fs');
const FormData = require('form-data');

const app = express();
app.use(cors());
const upload = multer({ dest: 'uploads/' });

app.post('/upload', upload.single('video'), async (req, res) => {
    const videoPath = req.file.path;
    const form = new FormData();
    form.append('file',fs.createReadStream(videoPath));
    const response = await axios.post('http://localhost:8000/predict', form, {headers: form.getHeaders()});
    fs.unlinkSync(videoPath);
    res.json(response.data);
});

app.listen(5000, () => {
    console.log("Backend lancé sur port 5000");
});