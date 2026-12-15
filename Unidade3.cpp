#include <opencv2/opencv.hpp>
#include <opencv2/geometry/2d.hpp>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

std::string escapeCsvField(const std::string& value)
{
    std::string escaped = "\"";
    for (char character : value)
    {
        if (character == '"')
        {
            escaped += "\"\"";
        }
        else
        {
            escaped += character;
        }
    }
    escaped += '"';
    return escaped;
}

int main(int argc, char* argv[])
{
    const std::string imagePath = argc > 1 ? argv[1] : "../formas.png";
    const cv::Mat image = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);

    if (image.empty())
    {
        std::cerr << "Erro: nao foi possivel carregar a imagem '" << imagePath << "'. Tente usar outro Path como argumento.\n";
        return 1;
    }

    const std::size_t separatorPosition = imagePath.find_last_of("/\\");
    const std::size_t extensionPosition = imagePath.find_last_of('.');
    const std::string outputBase =
        extensionPosition != std::string::npos &&
        (separatorPosition == std::string::npos || extensionPosition > separatorPosition)
            ? imagePath.substr(0, extensionPosition)
            : imagePath;
    const std::string csvPath = outputBase + "_dados.csv";
    const std::string labeledImagePath = outputBase + "_rotulada.png";

    const int patchSize = std::max(1, std::min(image.rows, image.cols) / 30);
    const int insetX = image.cols / 10;
    const int insetY = image.rows / 10;
    const std::vector<cv::Rect> illuminationRegions = {
        cv::Rect(insetX, insetY, patchSize, patchSize),
        cv::Rect(image.cols - insetX - patchSize, insetY, patchSize, patchSize),
        cv::Rect(insetX, image.rows - insetY - patchSize, patchSize, patchSize),
        cv::Rect(
            image.cols - insetX - patchSize,
            image.rows - insetY - patchSize,
            patchSize,
            patchSize),
        cv::Rect(
            (image.cols - patchSize) / 2,
            (image.rows - patchSize) / 2,
            patchSize,
            patchSize)
    };

    std::vector<double> sampleIlluminations;
    for (const cv::Rect& region : illuminationRegions)
    {
        sampleIlluminations.push_back(cv::mean(image(region))[0]);
    }
    std::sort(sampleIlluminations.begin(), sampleIlluminations.end());
    const double representativeIllumination = sampleIlluminations[sampleIlluminations.size() / 2];
    constexpr double lightBackgroundThreshold = 100.0;
    const bool lightBackground = representativeIllumination >= lightBackgroundThreshold;

    cv::Mat polarityAdjusted;
    if (lightBackground)
    {
        image.copyTo(polarityAdjusted);
    }
    else
    {
        cv::bitwise_not(image, polarityAdjusted);
    }

    cv::Mat background;
    const double backgroundSigma = std::max(
        15.0,
        0.05 * std::min(image.rows, image.cols));
    cv::GaussianBlur(
        polarityAdjusted,
        background,
        cv::Size(0, 0),
        backgroundSigma);
    cv::max(background, cv::Scalar(1), background);

    cv::Mat illuminationCorrected;
    cv::divide(polarityAdjusted, background, illuminationCorrected, 255.0, CV_8U);

    cv::Mat denoised;
    cv::GaussianBlur(illuminationCorrected, denoised, cv::Size(5, 5), 0);

    cv::Mat binary;
    const double thresholdValue = cv::threshold(
        denoised,
        binary,
        0,
        255,
        cv::THRESH_BINARY_INV | cv::THRESH_OTSU);

    std::cout << "Limiar Otsu utilizado: " << thresholdValue << '\n';
    std::cout << "Polaridade do fundo detectada: "
              << (lightBackground ? "claro\n" : "escuro\n");

    std::ofstream csvFile(csvPath);
    if (!csvFile)
    {
        std::cerr << "Erro: nao foi possivel criar o arquivo '" << csvPath << "'.\n";
        return 1;
    }
    csvFile << "source_image,background_polarity,otsu_threshold,component_id,shape,"
               "region_area,contour_area,centroid_x,centroid_y,perimeter,circularity,"
               "solidity,aspect_ratio,vertex_count,hu1,hu2,hu3,hu4,hu5,hu6,hu7\n";
    csvFile << std::setprecision(12) << std::defaultfloat;

    cv::Mat labels;
    const int componentCount = cv::connectedComponents(binary, labels, 8, CV_32S) - 1;

    cv::Mat labeledImage;
    cv::cvtColor(image, labeledImage, cv::COLOR_GRAY2BGR);

    std::vector<cv::Point> circleReference;
    cv::ellipse2Poly(cv::Point(0, 0), cv::Size(100, 100), 0, 0, 360, 5, circleReference);
    const std::vector<std::string> referenceNames = {
        "circulo",
        "quadrado",
        "retangulo",
        "triangulo"
    };
    const std::vector<std::vector<cv::Point>> referenceContours = {
        circleReference,
        {cv::Point(-100, -100), cv::Point(100, -100), cv::Point(100, 100), cv::Point(-100, 100)},
        {cv::Point(-150, -100), cv::Point(150, -100), cv::Point(150, 100), cv::Point(-150, 100)},
        {cv::Point(0, -120), cv::Point(-104, 60), cv::Point(104, 60)}
    };
    constexpr double minimumSolidity = 0.85;
    constexpr double minimumCircularity = 0.82;
    constexpr double squareAspectTolerance = 1.20;

    std::cout << "Componentes encontrados: " << componentCount << '\n';
    for (int label = 1; label <= componentCount; ++label)
    {
        cv::Mat componentMask;
        cv::compare(labels, cv::Scalar::all(label), componentMask, cv::CMP_EQ);

        const cv::Moments regionMoments = cv::moments(componentMask, true);
        if (regionMoments.m00 == 0)
        {
            std::cerr << "Erro: o componente " << label << " possui area nula.\n";
            return 1;
        }

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(
            componentMask.clone(),
            contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);
        if (contours.empty())
        {
            std::cerr << "Erro: nao foi possivel extrair o contorno do componente "
                      << label << ".\n";
            return 1;
        }

        int largestContourIndex = 0;
        for (int i = 1; i < static_cast<int>(contours.size()); ++i)
        {
            if (cv::contourArea(contours[i]) > cv::contourArea(contours[largestContourIndex]))
            {
                largestContourIndex = i;
            }
        }

        const std::vector<cv::Point>& contour = contours[largestContourIndex];
        const double perimeter = cv::arcLength(contour, true);
        const double contourArea = cv::contourArea(contour);
        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        const double hullArea = cv::contourArea(hull);
        const double circularity = perimeter > 0.0
            ? 4.0 * CV_PI * contourArea / (perimeter * perimeter)
            : 0.0;
        const double solidity = hullArea > 0.0 ? contourArea / hullArea : 0.0;

        const cv::RotatedRect rotatedRect = cv::minAreaRect(contour);
        const double shorterSide = std::min(rotatedRect.size.width, rotatedRect.size.height);
        const double aspectRatio = shorterSide > 0.0
            ? std::max(rotatedRect.size.width, rotatedRect.size.height) / shorterSide
            : 0.0;

        std::vector<cv::Point> approximatedContour;
        if (perimeter > 0.0)
        {
            cv::approxPolyDP(contour, approximatedContour, perimeter * 0.02, true);
        }
        const std::size_t vertexCount = approximatedContour.size();

        const cv::Moments contourMoments = cv::moments(contour);
        double huMoments[7];
        cv::HuMoments(contourMoments, huMoments);

        std::size_t bestReferenceIndex = 0;
        double bestMatch = cv::matchShapes(
            contour,
            referenceContours[bestReferenceIndex],
            cv::CONTOURS_MATCH_I1,
            0.0);
        for (std::size_t referenceIndex = 1; referenceIndex < referenceContours.size(); ++referenceIndex)
        {
            const double match = cv::matchShapes(
                contour,
                referenceContours[referenceIndex],
                cv::CONTOURS_MATCH_I1,
                0.0);
            if (match < bestMatch)
            {
                bestMatch = match;
                bestReferenceIndex = referenceIndex;
            }
        }

        if (solidity >= minimumSolidity)
        {
            if (vertexCount == 3)
            {
                bestReferenceIndex = 3;
            }
            else if (vertexCount == 4 && aspectRatio > 0.0)
            {
                bestReferenceIndex = aspectRatio <= squareAspectTolerance ? 1 : 2;
            }
            else if (vertexCount >= 5 && circularity >= minimumCircularity)
            {
                bestReferenceIndex = 0;
            }
        }

        const double centerX = regionMoments.m10 / regionMoments.m00;
        const double centerY = regionMoments.m01 / regionMoments.m00;
        const cv::Point centroid(cvRound(centerX), cvRound(centerY));

        cv::drawContours(
            labeledImage,
            contours,
            largestContourIndex,
            cv::Scalar(0, 255, 0),
            2);
        cv::circle(labeledImage, centroid, 4, cv::Scalar(255, 0, 0), cv::FILLED);
        const std::string componentLabel =
            std::to_string(label) + ": " + referenceNames[bestReferenceIndex];
        int textBaseline = 0;
        const double fontScale = 0.6;
        const int textThickness = 2;
        const cv::Size textSize = cv::getTextSize(
            componentLabel,
            cv::FONT_HERSHEY_SIMPLEX,
            fontScale,
            textThickness,
            &textBaseline);
        const cv::Point textPosition(
            std::max(0, std::min(centroid.x - textSize.width / 2, image.cols - textSize.width)),
            std::max(textSize.height, std::min(centroid.y + textSize.height / 2, image.rows - textBaseline)));
        cv::putText(
            labeledImage,
            componentLabel,
            textPosition,
            cv::FONT_HERSHEY_SIMPLEX,
            fontScale,
            cv::Scalar(0, 0, 255),
            textThickness,
            cv::LINE_AA);

        csvFile << escapeCsvField(imagePath) << ','
                << (lightBackground ? "claro" : "escuro") << ','
                << thresholdValue << ','
                << label << ','
                << referenceNames[bestReferenceIndex] << ','
                << regionMoments.m00 << ','
                << contourArea << ','
                << centerX << ','
                << centerY << ','
                << perimeter << ','
                << circularity << ','
                << solidity << ','
                << aspectRatio << ','
                << vertexCount;
        for (double huMoment : huMoments)
        {
            csvFile << ',' << huMoment;
        }
        csvFile << '\n';
        if (!csvFile)
        {
            std::cerr << "Erro ao gravar os dados do componente " << label
                      << " em '" << csvPath << "'.\n";
            return 1;
        }
    }

    csvFile.close();
    if (!csvFile)
    {
        std::cerr << "Erro ao finalizar o arquivo '" << csvPath << "'.\n";
        return 1;
    }

    try
    {
        if (!cv::imwrite(labeledImagePath, labeledImage))
        {
            std::cerr << "Erro: nao foi possivel salvar a imagem '"
                      << labeledImagePath << "'.\n";
            return 1;
        }
    }
    catch (const cv::Exception& error)
    {
        std::cerr << "Erro ao salvar a imagem '" << labeledImagePath
                  << "': " << error.what() << '\n';
        return 1;
    }

    std::cout << "Dados salvos em: " << csvPath << '\n'
              << "Imagem rotulada salva em: " << labeledImagePath << '\n';

    cv::imshow("Imagem original", image);
    cv::imshow("Rotulos sobre imagem", labeledImage);
    for(;;){
        if(cv::waitKey(0) == 27) break;
    }
    return 0;
}